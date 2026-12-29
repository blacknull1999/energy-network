// Linear recurrence h_t = a_t * h_{t-1} + b_t over dim 1 of (B, T, D) float tensors, with backward.
#include <torch/extension.h>
#include <omp.h>
torch::Tensor scan_fwd(torch::Tensor a, torch::Tensor b) {
  a = a.contiguous(); b = b.contiguous();
  auto h = torch::empty_like(b);
  const int64_t B = a.size(0), T = a.size(1), D = a.size(2);
  const float* pa = a.data_ptr<float>(); const float* pb = b.data_ptr<float>(); float* ph = h.data_ptr<float>();
  #pragma omp parallel for collapse(2)
  for (int64_t i = 0; i < B; i++)
    for (int64_t d0 = 0; d0 < D; d0 += 64) {
      int64_t d1 = std::min(D, d0 + 64);
      float acc[64] = {0};
      for (int64_t t = 0; t < T; t++) {
        int64_t off = (i * T + t) * D;
        for (int64_t d = d0; d < d1; d++) { acc[d - d0] = pa[off + d] * acc[d - d0] + pb[off + d]; ph[off + d] = acc[d - d0]; }
      }
    }
  return h;
}
std::vector<torch::Tensor> scan_bwd(torch::Tensor a, torch::Tensor h, torch::Tensor g) {
  a = a.contiguous(); h = h.contiguous(); g = g.contiguous();
  auto ga = torch::empty_like(a); auto gb = torch::empty_like(a);
  const int64_t B = a.size(0), T = a.size(1), D = a.size(2);
  const float* pa = a.data_ptr<float>(); const float* ph = h.data_ptr<float>(); const float* pg = g.data_ptr<float>();
  float* pga = ga.data_ptr<float>(); float* pgb = gb.data_ptr<float>();
  #pragma omp parallel for collapse(2)
  for (int64_t i = 0; i < B; i++)
    for (int64_t d0 = 0; d0 < D; d0 += 64) {
      int64_t d1 = std::min(D, d0 + 64);
      float G[64] = {0};
      for (int64_t t = T - 1; t >= 0; t--) {
        int64_t off = (i * T + t) * D;
        for (int64_t d = d0; d < d1; d++) {
          float an = (t + 1 < T) ? pa[off + D + d] : 0.f;
          G[d - d0] = pg[off + d] + an * G[d - d0];
          pgb[off + d] = G[d - d0];
          pga[off + d] = (t > 0) ? G[d - d0] * ph[off - D + d] : 0.f;
        }
      }
    }
  return {ga, gb};
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("fwd", &scan_fwd); m.def("bwd", &scan_bwd); }
