//! Session and application quit requests arrive on the window thread.
thread_local! {
    pub(crate) static GUARDED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(target_os = "macos")]
pub(crate) fn install(_: &eframe::CreationContext<'_>) {
    use objc2::runtime::{AnyObject, Imp, Sel};
    use objc2_app_kit::{NSApplication, NSApplicationTerminateReply as Reply, NSWindowStyleMask};

    extern "C-unwind" fn should_quit(_: &AnyObject, _: Sel, app: &NSApplication) -> Reply {
        if !GUARDED.get() {
            return Reply::TerminateNow;
        }
        let Some(window) = app.windows().iter().find(|w| {
            w.styleMask()
                .contains(NSWindowStyleMask::Closable | NSWindowStyleMask::Miniaturizable)
        }) else {
            return Reply::TerminateNow;
        };
        app.unhide(None);
        if window.isMiniaturized() {
            window.deminiaturize(None);
        }
        window.makeKeyAndOrderFront(None);
        window.performClose(None);
        Reply::TerminateCancel
    }

    let Some(delegate) = objc2::MainThreadMarker::new()
        .and_then(|mtm| NSApplication::sharedApplication(mtm).delegate())
    else {
        tracing::warn!("Cannot register Quit without the application delegate");
        return;
    };
    let object: &AnyObject = delegate.as_ref();
    let selector = objc2::sel!(applicationShouldTerminate:);
    // SAFETY: AppKit calls this static callback on the main thread with
    // (delegate, selector, application) and expects NSUInteger (Q on macOS).
    let added = unsafe {
        objc2::ffi::class_addMethod(
            std::ptr::from_ref(object.class()).cast_mut(),
            selector,
            std::mem::transmute::<
                extern "C-unwind" fn(&AnyObject, Sel, &NSApplication) -> Reply,
                Imp,
            >(should_quit),
            c"Q@:@".as_ptr(),
        )
    };
    if !added.as_bool() {
        tracing::warn!("Cannot register the application quit handler");
    }
}

/// Install the subclass during creation, when eframe holds a live HWND on its owning thread.
#[cfg(windows)]
pub(crate) fn install(cc: &impl raw_window_handle::HasWindowHandle) {
    use raw_window_handle::RawWindowHandle;
    use windows_sys::Win32::{
        Foundation::{HWND, LPARAM, LRESULT, WPARAM},
        UI::{
            Shell::{DefSubclassProc, RemoveWindowSubclass, SetWindowSubclass},
            WindowsAndMessaging::{PostMessageW, WM_CLOSE, WM_NCDESTROY, WM_QUERYENDSESSION},
        },
    };
    /// Handle a message on the owning thread with the live HWND and original
    /// parameters supplied by the subclass manager, retaining no pointers.
    unsafe extern "system" fn on_message(
        hwnd: HWND,
        msg: u32,
        w: WPARAM,
        l: LPARAM,
        id: usize,
        _: usize,
    ) -> LRESULT {
        unsafe {
            if msg == WM_QUERYENDSESSION && GUARDED.get() {
                PostMessageW(hwnd, WM_CLOSE, 0, 0);
                return 0;
            }
            if msg == WM_NCDESTROY {
                RemoveWindowSubclass(hwnd, Some(on_message), id);
            }
            DefSubclassProc(hwnd, msg, w, l)
        }
    }
    let Ok(RawWindowHandle::Win32(window)) = cc.window_handle().map(|h| h.as_raw()) else {
        tracing::warn!("Cannot register session end without a window handle");
        return;
    };
    let ok = unsafe { SetWindowSubclass(window.hwnd.get() as HWND, Some(on_message), 1, 0) };
    if ok == 0 {
        tracing::warn!("Cannot register the session quit handler");
    }
}
