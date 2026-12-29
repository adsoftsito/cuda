#include <iostream>
#include <cuda_runtime.h>

__global__ void vectorAdd(
    const float *A,
    const float *B,
    float *C,
    int N ) 
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < N)
    C[i] = A[i] + B[i];

}


int main() {
 
  const int N = 1024;
  const size_t bytes = N * sizeof(float);

  float *h_A = new float[N];
  float *h_B = new float[N];
  float *h_C = new float[N];

  for (int i=0; i<N; i++) {
    h_A[i] = i;
    h_B[i] = i * 1;
  }

  float *d_A, *d_B, *d_C;

  cudaMalloc(&d_A, bytes);
  cudaMalloc(&d_B, bytes);
  cudaMalloc(&d_C, bytes);

  cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice);
  cudaMemcpy(d_B, h_B, bytes, cudaMemcpyHostToDevice);

  int threads = 256;
  int blocks = (N + threads - 1) / threads;

  vectorAdd<<<blocks, threads>>> (d_A, d_B, d_C, N);
  cudaDeviceSynchronize();
  cudaMemcpy(h_C, d_C, bytes, cudaMemcpyDeviceToHost);

  std::cout << "GPU : " << h_C[0] << std::endl; 
  std::cout << "GPU : " << h_C[1] << std::endl; 
  std::cout << "GPU : " << h_C[2] << std::endl; 

  cudaFree(d_A);
  cudaFree(d_B);
  cudaFree(d_C);

  delete[] h_A;
  delete[] h_B;
  delete[] h_C;


  return 0;
}
