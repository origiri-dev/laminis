struct DrawUniforms {
    mvp: mat4x4<f32>,
    // `tint` multiplies the mesh's own baked vertex color -- used for the
    // editor selection highlight (see laminis_scene::Scene::renderables).
    tint: vec4<f32>,
};
@group(1) @binding(0) var<uniform> pc: DrawUniforms;

@group(0) @binding(0) var tex: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) color: vec3<f32>,
    @location(2) uv: vec2<f32>,
};

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) color: vec3<f32>,
    @location(1) uv: vec2<f32>,
};

@vertex
fn vs_main(input: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    out.position = pc.mvp * vec4<f32>(input.position, 1.0);
    out.color = input.color * pc.tint.rgb;
    out.uv = input.uv;
    return out;
}

@fragment
fn fs_main(input: VertexOutput) -> @location(0) vec4<f32> {
    let tex_color = textureSample(tex, samp, input.uv);
    return vec4<f32>(input.color * tex_color.rgb, 1.0);
}
