//! Layer / group / node structural requests that can't be `#[handler]`-derived.
//!
//! The rest of this domain (add / remove / move / duplicate / group / merge /
//! flatten / void params) is generated from the engine methods themselves:
//! tag a method `#[handler]` (see `crate::engine::layers` and friends), no entry
//! here. What remains is the one query whose engine return can't serialize
//! straight to the wire:
//!
//! - **`void_transform_info`** returns a composite `(ox, oy, w, h, Transform)`
//!   tuple that four engine tests destructure as-is. The wire wants a flat
//!   `{ ox, oy, w, h, mode, matrix }` (with `mode`/`matrix` *derived* from the
//!   `Transform`), so the shaping lives here rather than polluting the engine
//!   method's natural return type. The macro's "the signature is the wire" rule
//!   genuinely doesn't fit, which is exactly when a hand-written handler earns
//!   its keep.

use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::engine::protocol::{decode, RequestRegistration, Response};
use crate::layer::{LayerId, ObjectId, ObjectSource, TextProps, VectorObject};

/// `{ id }` selecting the void layer to query.
#[derive(Deserialize)]
#[cfg_attr(feature = "ts-export", derive(ts_rs::TS))]
pub struct VoidTransformInfoReq {
    pub id: LayerId,
}

/// Flat transform info for a void layer: `mode`/`matrix` derived from the
/// engine's `Transform` (6 affine floats for `Basic`, 9 homography floats for
/// `Perspective`; the frontend's `liftMatrix` picks the variant by `mode`).
#[derive(Serialize)]
#[cfg_attr(feature = "ts-export", derive(ts_rs::TS))]
pub struct VoidTransformInfoResp {
    pub ox: f32,
    pub oy: f32,
    pub w: f32,
    pub h: f32,
    pub mode: u32,
    pub matrix: Vec<f32>,
}

/// One generated object in a `set_vector_objects` request — the
/// serializable face of `VectorObject` for host-produced content (the
/// literate host's `live` layer). Path kinds bake their position into
/// layer-space geometry; `text` places via `x`/`y` like a tool click.
/// Every field but `kind` is optional so a spec only carries what its
/// kind reads.
#[derive(Deserialize)]
#[cfg_attr(feature = "ts-export", derive(ts_rs::TS))]
pub struct VectorObjectSpec {
    /// `rect` | `ellipse` | `circle` | `line` | `path` | `text` | `image`.
    pub kind: String,
    #[serde(default)]
    pub x: f64,
    #[serde(default)]
    pub y: f64,
    #[serde(default)]
    pub w: f64,
    #[serde(default)]
    pub h: f64,
    #[serde(default)]
    pub x2: f64,
    #[serde(default)]
    pub y2: f64,
    /// `path` vertices; `closed` turns the polyline into a polygon.
    #[serde(default)]
    pub points: Vec<[f64; 2]>,
    #[serde(default)]
    pub closed: bool,
    /// `spline` knots — the editable S9 source (the curve solves through
    /// them at realize). `ends` is the `[start, end]` pair of absolute
    /// tangent-anchor points for open splines.
    #[serde(default)]
    pub knots: Vec<[f64; 2]>,
    #[serde(default)]
    pub ends: Option<[[f64; 2]; 2]>,
    /// Non-printing guide: no fill/stroke emission; the shape draws as a
    /// dashed overlay and can constrain the pen (wall/snap).
    #[serde(default)]
    pub guide: bool,
    /// `image`: base64 RGBA8 pixels, `px_w`/`px_h` the pixel dims. `x`,`y`,
    /// `w`,`h` stay the display rect — the image is sampled into it.
    #[serde(default)]
    pub data: Option<String>,
    #[serde(default)]
    pub px_w: u32,
    #[serde(default)]
    pub px_h: u32,
    #[serde(default)]
    pub text: Option<String>,
    #[serde(default)]
    pub size: Option<f64>,
    #[serde(default)]
    pub font_family: Option<String>,
    /// Numeric type weight (100..900); absent is the face's regular default.
    #[serde(default)]
    pub weight: Option<f64>,
    /// Width axis as a percentage (100 normal); absent is the face default.
    #[serde(default)]
    pub stretch: Option<f64>,
    /// `[r, g, b, a]` sRGB bytes.
    #[serde(default)]
    pub fill: Option<[u8; 4]>,
    #[serde(default)]
    pub stroke: Option<[u8; 4]>,
    #[serde(default)]
    pub stroke_w: Option<f64>,
    /// Per-object affine `[a, b, c, d, e, f]` (canvas order: `x' = a·x +
    /// c·y + e`, `y' = b·x + d·y + f`), composed over the spec's own
    /// placement — a host's transform-bracket reach for rotated or
    /// scaled subtrees. Absent is identity.
    #[serde(default)]
    pub transform: Option<[f64; 6]>,
}

/// `{ id, objects }` — replace a vector layer's whole object list; the
/// response carries the stamped object ids in push order so the caller can
/// map hit-tests back to whatever produced each spec.
#[derive(Deserialize)]
#[cfg_attr(feature = "ts-export", derive(ts_rs::TS))]
pub struct SetVectorObjectsReq {
    pub id: LayerId,
    pub objects: Vec<VectorObjectSpec>,
}

fn solid(c: [u8; 4]) -> peniko::Brush {
    peniko::Brush::Solid(peniko::Color::from_rgba8(c[0], c[1], c[2], c[3]))
}

/// Spec → [`VectorObject`]; `None` for an unknown kind (the caller skips
/// it rather than failing the whole swap on one stray node). A spec
/// `transform` composes over whatever placement the kind built.
fn spec_to_object(spec: &VectorObjectSpec) -> Option<VectorObject> {
    let mut obj = spec_to_object_unplaced(spec)?;
    if let Some(t) = spec.transform {
        obj.transform = kurbo::Affine::new(t) * obj.transform;
    }
    Some(obj)
}

fn spec_to_object_unplaced(spec: &VectorObjectSpec) -> Option<VectorObject> {
    use kurbo::Shape;
    let (path, fill, stroke) = match spec.kind.as_str() {
        "rect" => (
            kurbo::Rect::new(spec.x, spec.y, spec.x + spec.w, spec.y + spec.h).to_path(0.1),
            spec.fill,
            spec.stroke.map(|c| (c, spec.stroke_w.unwrap_or(1.0))),
        ),
        "ellipse" | "circle" => (
            kurbo::Ellipse::new(
                (spec.x + spec.w / 2.0, spec.y + spec.h / 2.0),
                (spec.w / 2.0, spec.h / 2.0),
                0.0,
            )
            .to_path(0.1),
            spec.fill,
            spec.stroke.map(|c| (c, spec.stroke_w.unwrap_or(1.0))),
        ),
        "line" => (
            kurbo::Line::new((spec.x, spec.y), (spec.x2, spec.y2)).to_path(0.1),
            None,
            spec.stroke.map(|c| (c, spec.stroke_w.unwrap_or(1.0))),
        ),
        "path" => {
            if spec.points.len() < 2 {
                return None;
            }
            let mut path = kurbo::BezPath::new();
            path.move_to((spec.points[0][0], spec.points[0][1]));
            for p in &spec.points[1..] {
                path.line_to((p[0], p[1]));
            }
            if spec.closed {
                path.close_path();
            }
            (
                path,
                spec.fill,
                spec.stroke.map(|c| (c, spec.stroke_w.unwrap_or(1.0))),
            )
        }
        "image" => {
            use base64::{engine::general_purpose::STANDARD, Engine as _};
            let rgba = STANDARD.decode(spec.data.as_deref()?).ok()?;
            if spec.px_w == 0
                || spec.px_h == 0
                || rgba.len() != (spec.px_w * spec.px_h * 4) as usize
            {
                return None;
            }
            let (pw, ph) = (spec.px_w as f64, spec.px_h as f64);
            return Some(VectorObject {
                id: ObjectId::UNASSIGNED,
                // Natural-size path scaled down to the display rect: the
                // image fill samples under the same transform.
                transform: kurbo::Affine::translate((spec.x, spec.y))
                    * kurbo::Affine::scale_non_uniform(spec.w / pw, spec.h / ph),
                fill: Some(peniko::Brush::Image(peniko::ImageBrush::new(
                    peniko::ImageData {
                        data: peniko::Blob::from(rgba),
                        format: peniko::ImageFormat::Rgba8,
                        alpha_type: peniko::ImageAlphaType::Alpha,
                        width: spec.px_w,
                        height: spec.px_h,
                    },
                ))),
                stroke: None,
                guide: false,
                source: ObjectSource::Path(kurbo::Rect::new(0.0, 0.0, pw, ph).to_path(0.1)),
            });
        }
        "spline" => {
            if spec.knots.len() < 2 {
                return None;
            }
            return Some(VectorObject {
                id: ObjectId::UNASSIGNED,
                transform: kurbo::Affine::IDENTITY,
                fill: spec.fill.map(solid),
                stroke: spec.stroke.map(|c| {
                    (
                        kurbo::Stroke::new(spec.stroke_w.unwrap_or(1.0).max(0.1)),
                        solid(c),
                    )
                }),
                guide: spec.guide,
                source: ObjectSource::Spline(crate::layer::SplineShape {
                    knots: spec.knots.clone(),
                    closed: spec.closed,
                    ends: spec.ends,
                }),
            });
        }
        "text" => {
            let mut props = TextProps::new(spec.text.clone().unwrap_or_default());
            if let Some(f) = &spec.font_family {
                props.font_family = f.clone();
            }
            if let Some(w) = spec.weight {
                props.variations.insert("wght".into(), w.clamp(100.0, 900.0) as f32);
            }
            if let Some(w) = spec.stretch {
                props.variations.insert("wdth".into(), w.clamp(50.0, 200.0) as f32);
            }
            props.size = spec.size.unwrap_or(16.0).max(1.0) as f32;
            return Some(VectorObject::text(
                props,
                kurbo::Affine::translate((spec.x, spec.y)),
                spec.fill
                    .map(solid)
                    .unwrap_or_else(|| solid([0, 0, 0, 255])),
            ));
        }
        _ => return None,
    };
    Some(VectorObject {
        id: ObjectId::UNASSIGNED,
        transform: kurbo::Affine::IDENTITY,
        fill: fill.map(solid),
        stroke: stroke.map(|(c, w)| (kurbo::Stroke::new(w.max(0.1)), solid(c))),
        guide: spec.guide,
        source: ObjectSource::Path(path),
    })
}

pub fn registrations() -> Vec<RequestRegistration> {
    vec![
        RequestRegistration::new("void_transform_info", |engine, payload, _b| {
            let r: VoidTransformInfoReq = decode(payload)?;
            let value = match engine.void_transform_info(r.id) {
                Some((ox, oy, w, h, t)) => serde_json::to_value(VoidTransformInfoResp {
                    ox,
                    oy,
                    w,
                    h,
                    mode: t.mode_tag(),
                    matrix: t.wire_payload(),
                })
                .map_err(crate::engine::protocol::bad_payload)?,
                None => serde_json::Value::Null,
            };
            Ok(Response::json(value))
        })
        .send()
        .req::<VoidTransformInfoReq>()
        .resp::<Option<VoidTransformInfoResp>>(),
        RequestRegistration::new("set_vector_objects", |engine, payload, _b| {
            let r: SetVectorObjectsReq = decode(payload)?;
            let objects: Vec<VectorObject> = r.objects.iter().filter_map(spec_to_object).collect();
            let ids = engine
                .set_vector_objects(r.id, objects)
                .map_err(crate::engine::protocol::bad_payload)?;
            Ok(Response::json(json!({ "ids": ids })))
        })
        .send()
        .req::<SetVectorObjectsReq>()
        .resp_literal("{ ids: number[] }"),
    ]
}
