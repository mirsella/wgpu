//! What stands in for WGSL that GLSL ES 1.00 lacks, as text.

use alloc::{format, string::String};

use naga::valid::{Capabilities, ValidationFlags, Validator};

fn write(source: &str) -> super::Result<super::Shader> {
    let module = naga::front::wgsl::parse_str(source).unwrap();
    let info = Validator::new(ValidationFlags::all(), Capabilities::empty())
        .validate(&module)
        .unwrap();
    super::write(&module, &info, 0, &[], false, 16)
}

/// The result of a function in the vertex stage, or in the fragment stage with less exact integers.
fn write_function(stage: &str, body: &str) -> super::Result<String> {
    let io = match stage {
        "vertex" => "@builtin(vertex_index) index: u32) -> @builtin(position)",
        _ => "@location(0) @interpolate(flat) index: u32) -> @location(0)",
    };
    let source = format!("@{stage} fn main({io} vec4<f32> {{ let i = i32(index); {body} }}");
    write(&source).map(|shader| shader.source)
}

#[test]
fn loops_have_a_limit_if_only_the_step_counts() {
    let write_loop = |header: &str, body: &str| {
        let body = format!("var sum = 0; for ({header}) {{ {body} }} return vec4(f32(sum));");
        write_function("vertex", &body).unwrap()
    };
    assert!(write_loop("var n = 1; n < 8; n += 2", "sum += n;").contains("i1 < 4;"));
    assert!(write_loop("var n = 0; n <= 8; n++", "sum += n;").contains("i1 < 9;"));
    // The end is not a constant.
    assert!(write_loop("var n = 0; n < i; n++", "sum += n;").contains("while (true)"));
    // The body starts over.
    let body = "sum += n; if sum == 3 { n = 0; }";
    assert!(write_loop("var n = 0; n < 8; n++", body).contains("while (true)"));
}

#[test]
fn shifts_and_masks_round_down() {
    let write = |stage, value| write_function(stage, &format!("return vec4(f32({value}));"));
    for (value, expected) in [
        ("i >> 3u", "w_shift(p0, 8.0)"),
        ("i << 3u", "(p0 * 8)"),
        ("i & 1", "(w_low(p0, 2.0))"),
        (
            "i & 0x12",
            "w_low(w_shift(p0, 2.0), 2.0) * 2 + w_low(w_shift(p0, 16.0), 2.0) * 16",
        ),
        ("i & -2", "(w_shift(p0, 2.0) * 2)"),
    ] {
        let source = write("vertex", value).unwrap();
        assert!(source.contains(expected), "{value}: {source}");
    }
    // Fragment shaders may only have 11 bits.
    for value in ["i << 12u", "i >> 12u", "i & 0x1000", "i + 5000"] {
        write("vertex", value).unwrap();
        write("fragment", value).unwrap_err();
    }
}

#[test]
fn switches_are_chains() {
    let cases = "case 1u, 2u: { x = 1.0; } default: { x = 2.0; } case 3u: { x = 3.0; }";
    let body = format!("var x = 0.0; switch index {{ {cases} }} return vec4(x);");
    let source = write_function("vertex", &body).unwrap();
    let source: String = source.split_whitespace().collect();
    let expected = "if(s1==1||s1==2){l0=1.0;}elseif(s1==3){l0=3.0;}else{l0=2.0;}";
    assert!(source.contains(expected), "{source}");
}

#[test]
fn uniforms_hold_only_what_is_read() {
    let module = "struct Item { flags: u32, size: vec2<f32> }
        struct Block { unused: array<vec4<f32>, 2>, items: array<Item, 3>, color: vec4<f32> }
        @group(0) @binding(0) var<uniform> block: Block;
        @fragment fn main(@location(0) @interpolate(flat) i: u32) -> @location(0) vec4<f32> {
            let color = block.color; let flags = block.items[1].flags; let size = block.items[i].size;
            return color * color + vec4(size * size, f32(flags * flags), 1.0);
        }";
    let shader = write(module).unwrap();
    assert_eq!(shader.uniforms.len(), 1);
    assert_eq!(shader.uniforms[0].vectors, 2..6);
    assert_eq!(shader.uniforms[0].integers, [0, 4, 8]);
    // Only integers and what an index finds get a variable.
    let has_variable = |ty| shader.source.contains(&format!("{ty} e"));
    assert_eq!(
        ["vec4", "vec2", "int"].map(has_variable),
        [false, true, true]
    );
}
