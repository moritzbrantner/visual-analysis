#![cfg(feature = "external-tests")]
//! Native SAM acceptance against the pinned SlimSAM ONNX bundle and the COCO
//! two-cats fixture (640x480): the left cat lies around x 15..315, the right
//! cat around x 345..640.

use std::path::{Path, PathBuf};

use runtime_core::{OperationId, SurfaceRequest};

const LEFT_CAT: (u32, u32) = (130, 200);
const RIGHT_CAT: (u32, u32) = (450, 150);

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .find(|root| root.join("Cargo.toml").is_file() && root.join("crates/image").is_dir())
        .expect("visual-analysis workspace root")
        .to_path_buf()
}

fn segment(points: serde_json::Value, multimask_output: bool) -> serde_json::Value {
    let root = workspace_root();
    let fixture = root.join(".external-test-tools/visual-fixtures/coco-000000039769.png");
    assert!(
        fixture.is_file(),
        "missing segmentation fixture {}; run scripts/setup_visual_acceptance_fixtures.sh",
        fixture.display()
    );
    image_analysis_segmentation::surface::run_surface_operation(SurfaceRequest {
        operation: OperationId::new("image.segmentation.segment"),
        input: serde_json::json!({
            "imagePath": fixture,
            "modelRoot": root.join(".model-runtime"),
            "autoDownload": true,
            "points": points,
            "multimaskOutput": multimask_output
        }),
    })
    .expect("run segmentation surface")
    .value
}

fn decode_mask(segment: &serde_json::Value) -> (u32, Vec<bool>) {
    let width = segment["mask"]["width"].as_u64().unwrap() as u32;
    let mut data = Vec::new();
    let mut active = false;
    for count in segment["mask"]["counts"].as_array().unwrap() {
        data.extend(std::iter::repeat_n(
            active,
            count.as_u64().unwrap() as usize,
        ));
        active = !active;
    }
    (width, data)
}

fn contains(segment: &serde_json::Value, (x, y): (u32, u32)) -> bool {
    let (width, data) = decode_mask(segment);
    data[(y * width + x) as usize]
}

fn only_segment(value: &serde_json::Value) -> &serde_json::Value {
    assert_eq!(value["executed"], true);
    assert_eq!(
        value["count"], 1,
        "multimaskOutput=false returns one mask: {value}"
    );
    &value["segments"][0]
}

#[test]
#[ignore = "downloads/uses the pinned SlimSAM ONNX bundle and requires ONNX Runtime"]
fn foreground_point_segments_the_left_cat_at_source_dimensions() {
    let value = segment(
        serde_json::json!([{"x": LEFT_CAT.0, "y": LEFT_CAT.1, "label": "foreground"}]),
        false,
    );
    assert_eq!(
        value["imageSize"],
        serde_json::json!({"width": 640, "height": 480})
    );
    let cat = only_segment(&value);
    assert_eq!(cat["mask"]["width"], 640);
    assert_eq!(cat["mask"]["height"], 480);
    assert_eq!(decode_mask(cat).1.len(), 640 * 480);
    assert!(contains(cat, LEFT_CAT));
    assert!(
        !contains(cat, RIGHT_CAT),
        "left-cat mask leaked onto the right cat"
    );
    let region = &cat["region"];
    let right = region["x"].as_u64().unwrap() + region["width"].as_u64().unwrap();
    assert!(
        right <= 340,
        "left-cat mask must stay left of the right cat: {region}"
    );
    assert!(region["height"].as_u64().unwrap() >= 300, "{region}");
    let active = cat["activePixels"].as_u64().unwrap();
    assert!(
        (25_000..=80_000).contains(&active),
        "left-cat area {active}"
    );
    assert!(cat["score"].as_f64().unwrap() > 0.8);
}

#[test]
#[ignore = "downloads/uses the pinned SlimSAM ONNX bundle and requires ONNX Runtime"]
fn cumulative_points_keep_foreground_and_exclude_background() {
    // Interactive callers resend every accumulated point, like the browser
    // adapter: first one foreground click, then a background click added.
    let first = segment(
        serde_json::json!([{"x": RIGHT_CAT.0, "y": RIGHT_CAT.1, "label": "foreground"}]),
        false,
    );
    let right_cat = only_segment(&first);
    assert!(contains(right_cat, RIGHT_CAT));
    assert!(
        right_cat["region"]["x"].as_u64().unwrap() >= 300,
        "{}",
        right_cat["region"]
    );

    let refined = segment(
        serde_json::json!([
            {"x": RIGHT_CAT.0, "y": RIGHT_CAT.1, "label": "foreground"},
            {"x": LEFT_CAT.0, "y": LEFT_CAT.1, "label": "background"}
        ]),
        false,
    );
    let refined = only_segment(&refined);
    assert!(contains(refined, RIGHT_CAT));
    assert!(
        !contains(refined, LEFT_CAT),
        "background point must be excluded"
    );
}

#[test]
#[ignore = "downloads/uses the pinned SlimSAM ONNX bundle and requires ONNX Runtime"]
fn multimask_output_returns_scored_candidates_in_descending_order() {
    let value = segment(
        serde_json::json!([{"x": LEFT_CAT.0, "y": LEFT_CAT.1, "label": "foreground"}]),
        true,
    );
    let segments = value["segments"].as_array().unwrap();
    assert_eq!(segments.len(), 3, "SlimSAM decodes three candidate masks");
    let scores = segments
        .iter()
        .map(|segment| segment["score"].as_f64().unwrap())
        .collect::<Vec<_>>();
    assert!(
        scores.windows(2).all(|pair| pair[0] >= pair[1]),
        "{scores:?}"
    );
    assert!(segments.iter().all(|segment| contains(segment, LEFT_CAT)));
}
