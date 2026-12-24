//! Fixtures shared by the unit tests of several modules.

use video_analysis_core::ObservationKind;

use crate::reference_library::ReferenceLibrary;

pub(crate) fn library() -> ReferenceLibrary {
    let mut library = ReferenceLibrary::new();
    library
        .add_reference(
            "einstein",
            "Albert Einstein",
            ObservationKind::Face,
            [1.0, 0.0],
        )
        .unwrap();
    library
        .add_reference("curie", "Marie Curie", ObservationKind::Face, [0.0, 1.0])
        .unwrap();
    library
}
