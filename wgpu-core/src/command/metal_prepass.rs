use core::cell::Cell;

std::thread_local! {
    static BATCH_SRGB: Cell<bool> = const { Cell::new(false) };
}

/// Batch adjacent sRGB passes and omit empty pre-passes for this Metal frame.
///
/// The scope does not propagate to other threads.
pub fn with_metal_srgb_pass_batching<R>(render: impl FnOnce() -> R) -> R {
    struct Restore<'a>(&'a Cell<bool>, bool);
    impl Drop for Restore<'_> {
        fn drop(&mut self) {
            self.0.set(self.1);
        }
    }
    BATCH_SRGB.with(|enabled| {
        let _restore = Restore(enabled, enabled.replace(true));
        render()
    })
}

/// Is this thread currently encoding with sRGB pass batching enabled?
pub fn metal_srgb_pass_batching() -> bool {
    BATCH_SRGB.get()
}

pub(super) fn is_srgb_pass_pair(draw: Option<&str>, composite: Option<&str>) -> bool {
    matches!(
        (draw, composite),
        (Some("ui"), Some("srgb_ui_composite_pass"))
            | (Some("srgb_sprite_pass"), Some("srgb_composite_pass"))
    )
}

pub(super) fn can_omit(
    discard_fixups_empty: bool,
    query_resets_empty: bool,
    indirect_validation_empty: bool,
) -> bool {
    metal_srgb_pass_batching()
        && discard_fixups_empty
        && query_resets_empty
        && indirect_validation_empty
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_ordered_draw_composite_pairs_batch() {
        assert!(is_srgb_pass_pair(
            Some("ui"),
            Some("srgb_ui_composite_pass")
        ));
        assert!(is_srgb_pass_pair(
            Some("srgb_sprite_pass"),
            Some("srgb_composite_pass")
        ));
        assert!(!is_srgb_pass_pair(Some("ui"), Some("srgb_composite_pass")));
        assert!(!is_srgb_pass_pair(
            Some("srgb_composite_pass"),
            Some("srgb_sprite_pass")
        ));
        assert!(!is_srgb_pass_pair(Some("srgb_sprite_pass"), None));
    }

    #[test]
    fn real_prepass_work_is_not_omitted() {
        assert!(!can_omit(true, true, true));
        with_metal_srgb_pass_batching(|| {
            assert!(can_omit(true, true, true));
            assert!(!can_omit(false, true, true));
            assert!(!can_omit(true, false, true));
            assert!(!can_omit(true, true, false));
        });
        assert!(!can_omit(true, true, true));
    }

    #[test]
    fn metal_scope_stays_on_its_thread_and_unwinds() {
        let result = std::panic::catch_unwind(|| {
            with_metal_srgb_pass_batching(|| {
                assert!(!std::thread::spawn(metal_srgb_pass_batching).join().unwrap());
                with_metal_srgb_pass_batching(|| assert!(can_omit(true, true, true)));
                assert!(can_omit(true, true, true));
                panic!("end the render scope");
            });
        });
        assert!(result.is_err());
        assert!(!can_omit(true, true, true));
    }
}
