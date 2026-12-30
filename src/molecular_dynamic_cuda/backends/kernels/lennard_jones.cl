__kernel void forces(__global const float4 *positions,
                     __global float4 *result, __global float *energies,
                     const int n, const float4 box, const float epsilon,
                     const float sigma2, const float cutoff2, const float shift) {
    int i = get_global_id(0);
    float4 force = (float4)(0);
    float energy = 0;
    for (int j = 0; j < n; ++j) {
        if (i == j) continue;
        float4 delta = positions[i] - positions[j];
        delta.xyz -= box.xyz * rint(delta.xyz / box.xyz);
        float r2 = dot(delta, delta);
        if (r2 == 0) {
            energy = NAN;
        } else if (r2 < cutoff2) {
            float sr2 = sigma2 / r2;
            float sr6 = sr2 * sr2 * sr2;
            force += (24 * epsilon * sr6 * (2 * sr6 - 1) / r2) * delta;
            energy += 4 * epsilon * sr6 * (sr6 - 1) - shift;
        }
    }
    result[i] = force;
    energies[i] = energy * 0.5f;
}
