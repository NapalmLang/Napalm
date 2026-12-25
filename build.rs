//! Links the LLVM C API used by the LLVM trace tier (`llvm-jit` feature).
//!
//! On Windows the official LLVM release ships its static libraries built with
//! the static CRT (/MT) and an rpmalloc-replaced `malloc`, which cannot be mixed
//! into a /MD Rust binary. `LLVM-C.dll` exports the complete C API with its own
//! CRT inside, so we link its import library as a *delay-loaded* DLL: the
//! runtime loads it explicitly before the first LLVM call (see
//! `napalm_tracing_jit/llvm.rs`), and a missing DLL only disables the LLVM tier.
//!
//! macOS gets the same behaviour from `-lazy_library` when the libLLVM in use
//! allows it (see `link_llvm_lazily_on_macos`).
//!
//! LLVM is located through `LLVM_SYS_231_PREFIX` (see `.cargo/config.toml`).

use std::env;
use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=LLVM_SYS_231_PREFIX");
    if env::var_os("CARGO_FEATURE_LLVM_JIT").is_none() {
        return;
    }
    match env::var("CARGO_CFG_TARGET_OS").as_deref() {
        Ok("windows") => {}
        // Other hosts link libLLVM dynamically through llvm-sys itself. Look for
        // a bundled copy next to the executable first, so distributions can ship
        // libLLVM alongside napalm instead of requiring a system install.
        Ok("macos") => {
            println!("cargo:rustc-link-arg=-Wl,-rpath,@executable_path");
            link_llvm_lazily_on_macos();
            return;
        }
        _ => {
            println!("cargo:rustc-link-arg=-Wl,-rpath,$ORIGIN");
            return;
        }
    }

    let prefix = env::var_os("LLVM_SYS_231_PREFIX").map(PathBuf::from).unwrap_or_else(|| {
        panic!(
            "the `llvm-jit` feature needs LLVM 23.1: set LLVM_SYS_231_PREFIX to an extracted \
             clang+llvm-23.1.x-x86_64-pc-windows-msvc release, or build with --no-default-features"
        )
    });
    let import_lib = prefix.join("lib").join("LLVM-C.lib");
    let dll = prefix.join("bin").join("LLVM-C.dll");
    assert!(import_lib.is_file(), "missing {}", import_lib.display());
    assert!(dll.is_file(), "missing {}", dll.display());

    println!("cargo:rustc-link-search=native={}", prefix.join("lib").display());
    println!("cargo:rustc-link-lib=dylib=LLVM-C");
    println!("cargo:rustc-link-lib=delayimp");
    println!("cargo:rustc-link-arg=/DELAYLOAD:LLVM-C.dll");
    // Fallback location used when LLVM-C.dll is neither next to the executable
    // nor on PATH (overridable at run time with NAPALM_LLVM_DLL).
    println!("cargo:rustc-env=NAPALM_LLVM_DLL={}", dll.display());

    // Bundle: copy the self-contained DLL (it imports only Windows system DLLs)
    // next to the produced napalm.exe, i.e. into target/<profile>/. A Napalm
    // distribution is then just `napalm.exe` + `LLVM-C.dll` (+ LLVM's license).
    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR"));
    let profile_dir = out_dir
        .ancestors()
        .find(|dir| dir.file_name().is_some_and(|name| name == "build"))
        .and_then(|build| build.parent());
    if let Some(profile_dir) = profile_dir {
        let target = profile_dir.join("LLVM-C.dll");
        let stale = match (std::fs::metadata(&target), std::fs::metadata(&dll)) {
            (Ok(have), Ok(want)) => have.len() != want.len() || have.modified().ok() < want.modified().ok(),
            _ => true,
        };
        if stale {
            if let Err(error) = std::fs::copy(&dll, &target) {
                println!("cargo:warning=cannot bundle LLVM-C.dll into {}: {error}", profile_dir.display());
            }
        }
    }
}

/// macOS loads every linked dylib before `main`. libLLVM is 170 MB with
/// thousands of static constructors, so that costs about 12 ms and 3 MB of
/// every start, although only the LLVM trace tier ever calls into it.
/// `-lazy_library` makes dyld load it at the first LLVM call instead, like
/// /DELAYLOAD on Windows; `load_llvm_library` (napalm_tracing_jit/llvm.rs)
/// opens it explicitly first, so a missing library only disables the tier.
///
/// The linker honours the option only for a deployment target of macOS 27 or
/// later. The target is raised only as far as libLLVM's own minimum: an
/// executable cannot run on a system older than the libraries it needs, so
/// that does not narrow where it runs. With an older libLLVM and an older
/// target nothing changes and the library is loaded at start as before.
fn link_llvm_lazily_on_macos() {
    const LAZY_LOAD_MINIMUM: (u32, u32) = (27, 0);

    println!("cargo:rerun-if-env-changed=MACOSX_DEPLOYMENT_TARGET");
    println!("cargo:rerun-if-env-changed=NAPALM_EAGER_LLVM");
    if env::var_os("NAPALM_EAGER_LLVM").is_some() {
        return;
    }
    // llvm-sys (`links = "llvm-23"`) reports where it found LLVM. The option
    // must name the very path `-lLLVM-23` resolves to, or the linker records
    // a second, eager reference to the same library.
    let (Some(libdir), Some(llvm_config)) =
        (env::var_os("DEP_LLVM_23_LIBDIR").map(PathBuf::from), env::var_os("DEP_LLVM_23_CONFIG_PATH"))
    else {
        return;
    };
    let Some(name) = std::process::Command::new(llvm_config)
        .args(["--link-shared", "--libnames"])
        .output()
        .ok()
        .filter(|output| output.status.success())
        .and_then(|output| String::from_utf8(output.stdout).ok())
        .and_then(|names| {
            let mut names = names.split_whitespace();
            // One shared library holds all of LLVM; anything else is unexpected.
            names.next().filter(|_| names.next().is_none()).map(str::to_owned)
        })
    else {
        return;
    };
    let dylib = libdir.join(name);
    println!("cargo:rerun-if-changed={}", dylib.display());
    let Some(library) = MachLibrary::read(&dylib) else { return };
    let target = env::var("MACOSX_DEPLOYMENT_TARGET")
        .ok()
        .and_then(|text| {
            let mut parts = text.split('.').map(|part| part.parse::<u32>().ok());
            Some((parts.next()??, parts.next().unwrap_or(Some(0))?))
        })
        .unwrap_or((0, 0));
    let effective = target.max(library.minimum_os);
    if effective < LAZY_LOAD_MINIMUM {
        return;
    }
    if target < effective {
        // The last version flag on the linker command line wins.
        println!("cargo:rustc-link-arg=-mmacosx-version-min={}.{}", effective.0, effective.1);
    }
    println!("cargo:rustc-link-arg=-Wl,-lazy_library,{}", dylib.display());
    println!("cargo:rustc-env=NAPALM_LLVM_DYLIB={}", library.install_name);
}

/// The two facts needed from a 64-bit Mach-O dynamic library.
struct MachLibrary {
    /// Path recorded in executables that link it (`LC_ID_DYLIB`).
    install_name: String,
    /// Oldest macOS it runs on, as (major, minor).
    minimum_os: (u32, u32),
}

impl MachLibrary {
    fn read(path: &std::path::Path) -> Option<Self> {
        use std::io::Read as _;
        // The header and load commands sit at the start of the file.
        let mut bytes = Vec::new();
        std::fs::File::open(path).ok()?.take(1 << 20).read_to_end(&mut bytes).ok()?;
        Self::parse(&bytes)
    }

    fn parse(bytes: &[u8]) -> Option<Self> {
        const MH_MAGIC_64: u32 = 0xfeed_facf;
        const LC_ID_DYLIB: u32 = 0xd;
        const LC_VERSION_MIN_MACOSX: u32 = 0x24;
        const LC_BUILD_VERSION: u32 = 0x32;
        const PLATFORM_MACOS: u32 = 1;

        let word = |offset: usize| -> Option<u32> {
            Some(u32::from_le_bytes(bytes.get(offset..offset + 4)?.try_into().ok()?))
        };
        let version = |encoded: u32| (encoded >> 16, (encoded >> 8) & 0xff);
        // Universal (fat) libraries start with another magic and are left alone.
        if word(0)? != MH_MAGIC_64 {
            return None;
        }
        let commands = word(16)?;
        let mut offset = 32;
        let mut install_name = None;
        let mut minimum_os = None;
        for _ in 0..commands {
            let command = word(offset)?;
            let size = word(offset + 4)? as usize;
            match command {
                LC_ID_DYLIB => {
                    let start = offset + word(offset + 8)? as usize;
                    let name = bytes.get(start..offset + size)?;
                    let end = name.iter().position(|&byte| byte == 0).unwrap_or(name.len());
                    install_name = Some(String::from_utf8(name[..end].to_vec()).ok()?);
                }
                LC_BUILD_VERSION if word(offset + 8)? == PLATFORM_MACOS => {
                    minimum_os = Some(version(word(offset + 12)?));
                }
                LC_VERSION_MIN_MACOSX => minimum_os = Some(version(word(offset + 8)?)),
                _ => {}
            }
            offset = offset.checked_add(size.max(8))?;
        }
        Some(Self { install_name: install_name?, minimum_os: minimum_os? })
    }
}
