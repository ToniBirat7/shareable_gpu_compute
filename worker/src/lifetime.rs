//! Windows: every process the agent starts ends when the agent does, however
//! it ends. What `PR_SET_PDEATHSIG` does on Linux (`dies_with_us`), done the
//! Windows way: the agent puts itself in a job that kills what is in it when
//! its last handle closes, which is when the agent's process is gone. Its
//! children are in the job from birth, so a trainer can never be left holding
//! the card after a crash.
//!
//! A process meant to outlive the agent (the pool's coordinator it runs after
//! a takeover, the release it starts again as) leaves the job as it starts,
//! with `outlives_us`.

#[cfg(windows)]
mod imp {
    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::System::JobObjects::{
        AssignProcessToJobObject, CreateJobObjectW, JobObjectExtendedLimitInformation, SetInformationJobObject,
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JOB_OBJECT_LIMIT_BREAKAWAY_OK, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    pub fn hold_children() -> Result<(), String> {
        // SAFETY: plain Win32 calls on a handle this function owns; the
        // structure is zeroed, then the one field that matters is set.
        unsafe {
            let job = CreateJobObjectW(std::ptr::null(), std::ptr::null());
            if job.is_null() {
                return Err(format!("CreateJobObject: {}", std::io::Error::last_os_error()));
            }
            let mut limits: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
            limits.BasicLimitInformation.LimitFlags =
                JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE | JOB_OBJECT_LIMIT_BREAKAWAY_OK;
            let set = SetInformationJobObject(
                job,
                JobObjectExtendedLimitInformation,
                &limits as *const _ as *const core::ffi::c_void,
                std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
            );
            if set == 0 || AssignProcessToJobObject(job, GetCurrentProcess()) == 0 {
                let e = std::io::Error::last_os_error();
                CloseHandle(job);
                return Err(format!("the agent's job: {e}"));
            }
            // The handle is never closed: the process ending closes it, and
            // that is the moment everything in the job is to end.
        }
        Ok(())
    }
}

/// Put this process, and so everything it starts from now on, in a job that
/// ends them with it. Windows only; Linux has `dies_with_us`.
pub fn hold_children() {
    #[cfg(windows)]
    if let Err(e) = imp::hold_children() {
        // Not fatal: the agent runs as it did before, and says why a crash
        // could leave a trainer behind.
        eprintln!("  children may outlive this agent: {e}");
    }
}

/// `CREATE_BREAKAWAY_FROM_JOB`, for a process meant to outlive the agent.
#[cfg(windows)]
const BREAKAWAY: u32 = 0x0100_0000;

/// Start `cmd` outside the agent's job where Windows allows it, and inside it
/// where it does not (a job above the agent's that forbids leaving).
pub fn outlives_us(cmd: &mut std::process::Command, flags: u32) -> std::io::Result<std::process::Child> {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(flags | BREAKAWAY);
        if let Ok(child) = cmd.spawn() {
            return Ok(child);
        }
        cmd.creation_flags(flags);
    }
    let _ = flags;
    cmd.spawn()
}

/// Start `cmd` outside the agent's job, or not at all: for a process that
/// has to outlive this one, where starting inside the job would see it ended
/// the moment this one ends.
#[cfg_attr(not(windows), allow(dead_code))]
pub fn outside_job(cmd: &mut std::process::Command) -> std::io::Result<std::process::Child> {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(BREAKAWAY);
    }
    cmd.spawn()
}

/// Keep this process's own stdin, stdout and stderr out of what a child
/// inherits. Windows hands a child every inheritable handle its parent has,
/// so a process started to outlive this one (`login::detach`) held the pipe a
/// caller was reading this one's output from, and the caller, waiting for it
/// to close, waited as long as the coordinator ran. A child given these on
/// purpose (`Stdio::inherit`) still gets a copy made for it.
pub fn keep_our_handles() {
    #[cfg(windows)]
    {
        use windows_sys::Win32::Foundation::{SetHandleInformation, HANDLE_FLAG_INHERIT, INVALID_HANDLE_VALUE};
        use windows_sys::Win32::System::Console::{
            GetStdHandle, STD_ERROR_HANDLE, STD_INPUT_HANDLE, STD_OUTPUT_HANDLE,
        };
        for which in [STD_INPUT_HANDLE, STD_OUTPUT_HANDLE, STD_ERROR_HANDLE] {
            // SAFETY: a flag changed on a handle this process holds; a null
            // or invalid one is skipped.
            unsafe {
                let h = GetStdHandle(which);
                if !h.is_null() && h != INVALID_HANDLE_VALUE {
                    SetHandleInformation(h, HANDLE_FLAG_INHERIT, 0);
                }
            }
        }
    }
}
