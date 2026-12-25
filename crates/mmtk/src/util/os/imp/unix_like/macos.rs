use crate::util::address::Address;
use crate::util::os::imp::unix_like::unix_common;
use crate::util::os::*;
use std::io::Result;

/// MacOS implementation of the `OS` trait.
pub struct MacOS;

impl OSMemory for MacOS {
    // Apple Silicon uses 16K pages.
    #[cfg(target_arch = "aarch64")]
    const LOG_BYTES_IN_PAGE: u8 = 14;
    #[cfg(not(target_arch = "aarch64"))]
    const LOG_BYTES_IN_PAGE: u8 = 12;

    fn dzmmap(
        start: Address,
        size: usize,
        strategy: MmapStrategy,
        annotation: &MmapAnnotation<'_>,
    ) -> MmapResult<Address> {
        // Annotation is ignored on macOS
        // Huge page is ignored on macOS

        // Every call creates a fresh anonymous mapping (MAP_FIXED replaces
        // whatever was there), and the kernel hands those pages out zero-filled
        // on first touch. Zeroing them here as well would touch, and therefore
        // commit, the whole range up front: tens of megabytes of side metadata
        // and heap that a small program never uses.
        unix_common::mmap(start, size, strategy, annotation)
    }

    fn dzmmap_anywhere(
        size: usize,
        align: usize,
        strategy: MmapStrategy,
        annotation: &MmapAnnotation<'_>,
    ) -> MmapResult<Address> {
        if matches!(strategy.prot, MmapProtection::NoAccess) && !strategy.reserve {
            if let Some(start) = reserve_address_range(size, align) {
                return Ok(start);
            }
        }
        unix_common::mmap_anywhere(size, align, strategy, annotation)
    }

    fn dzmmap_preferred(
        start: Address,
        size: usize,
        align: usize,
        strategy: MmapStrategy,
        annotation: &MmapAnnotation<'_>,
    ) -> MmapResult<Address> {
        // Fresh anonymous memory is already zero-filled (see `dzmmap`).
        unix_common::mmap_preferred(start, size, align, strategy, annotation)
    }

    fn munmap(start: Address, size: usize) -> Result<()> {
        unix_common::munmap(start, size)
    }

    fn set_memory_access(start: Address, size: usize, prot: MmapProtection) -> Result<()> {
        unix_common::mprotect(start, size, prot)
    }

    fn is_mmap_oom(os_errno: i32) -> bool {
        unix_common::is_mmap_oom(os_errno)
    }

    fn panic_if_unmapped(_start: Address, _size: usize) {
        // Unimplemented for now
    }
}

/// Reserve `size` bytes of address space, aligned to `align`, without access.
///
/// A quarantine only keeps other mappings out of a range; MMTk maps the parts
/// it uses later with `MAP_FIXED`, which replaces the reservation piece by
/// piece.  The side metadata quarantine is about 20 TiB, and `mmap` makes the
/// kernel walk that whole range, when the mapping is created and again when
/// the process exits: around 30 ms per process, more than the rest of a small
/// program.  An entry whose *maximum* protection is "none" can never be
/// accessed, so the kernel has nothing to walk and both steps are free.  The
/// kernel also aligns the range itself, so there is no padding to trim.
fn reserve_address_range(size: usize, align: usize) -> Option<Address> {
    debug_assert!(align.is_power_of_two());
    let mut address: libc::mach_vm_address_t = 0;
    let result = unsafe {
        libc::mach_vm_map(
            libc::mach_task_self(),
            &mut address,
            size as libc::mach_vm_size_t,
            (align - 1) as libc::mach_vm_offset_t,
            libc::VM_FLAGS_ANYWHERE,
            0, // MEMORY_OBJECT_NULL: anonymous memory
            0,
            0, // do not copy
            libc::VM_PROT_NONE,
            libc::VM_PROT_NONE,
            libc::VM_INHERIT_COPY as libc::vm_inherit_t,
        )
    };
    if result != libc::KERN_SUCCESS || address == 0 {
        return None;
    }
    Some(unsafe { Address::from_usize(address as usize) })
}

impl MmapStrategy {
    /// get the flags for POSIX mmap.
    pub fn get_posix_mmap_flags(&self, fixed: bool) -> i32 {
        let mut flags = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS;
        if fixed {
            flags |= libc::MAP_FIXED;
        }
        // replace is isgnored on macOS
        if !self.reserve {
            flags |= libc::MAP_NORESERVE;
        }
        flags
    }
}

impl OSProcess for MacOS {
    type ProcessIDType = unix_common::ProcessIDType;
    type ThreadIDType = unix_common::ThreadIDType;

    fn get_process_memory_maps() -> Result<String> {
        // Get the current process ID (replace this with a specific PID if needed)
        let pid = std::process::id();

        // Execute the vmmap command
        let output = std::process::Command::new("vmmap")
            .arg(pid.to_string()) // Pass the PID as an argument
            .output() // Capture the output
            .expect("Failed to execute vmmap command");

        // Check if the command was successful
        if output.status.success() {
            // Convert the command output to a string
            let output_str =
                std::str::from_utf8(&output.stdout).expect("Failed to convert output to string");
            Ok(output_str.to_string())
        } else {
            // Handle the error case
            let error_message = std::str::from_utf8(&output.stderr)
                .expect("Failed to convert error message to string");
            Err(std::io::Error::other(format!(
                "Failed to get process memory map: {}",
                error_message
            )))
        }
    }

    fn get_process_id() -> Result<Self::ProcessIDType> {
        unix_common::get_process_id()
    }

    fn get_thread_id() -> Result<Self::ThreadIDType> {
        unix_common::get_thread_id()
    }

    fn get_total_num_cpus() -> CoreNum {
        unimplemented!()
    }

    fn bind_current_thread_to_core(_core_id: CoreId) {
        unimplemented!()
    }

    fn bind_current_thread_to_cpuset(_core_ids: &[CoreId]) {
        unimplemented!()
    }
}
