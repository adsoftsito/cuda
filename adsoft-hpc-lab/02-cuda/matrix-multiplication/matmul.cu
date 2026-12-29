#include <iostream>
#include <cuda_runtime.h>

#define N 1024;

__global__ void matmul(
    const float *A,
    const float *B,
    float *C,
    int n ) 
{
  int row = blockIdx.y * blockDim.y + threadIdx.y;
  int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (row < n && col < n) {
    float sum = 0.0f;
    for (int k=0; k<n; k++) {
      sum += A[row * n + k] *
	     B[k * n + col]; 
    }
    C[row * n + col] = sum;
  }
}


int main() {

  const int size = N * N; 
  const size_t bytes = size * sizeof(float);

  float *h_A = new float[size];
  float *h_B = new float[size];
  float *h_C = new float[size];

  for (int i=0; i<size; i++) {
    h_A[i] = 1.0f;
    h_B[i] = 2.0f;
  }

  float *d_A, *d_B, *d_C;

  cudaMalloc(&d_A, bytes);
  cudaMalloc(&d_B, bytes);
  cudaMalloc(&d_C, bytes);

  cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice);
  cudaMemcpy(d_B, h_B, bytes, cudaMemcpyHostToDevice);

  dim3 threads(16, 16);
  dim3 blocks (
	(N + 15) / 16,
	(N + 15) / 16
  );

  cudaEvent_t start, stop;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);
  cudaEventRecord(start);

  matmul<<<blocks, threads>>> (d_A, d_B, d_C, N);
  
  cudaEventRecord(stop);
  cudaEventSynchronize(stop);

  float milliseconds = 0;
  cudaEventElapsedTime(&milliseconds, start, stop);

  cudaMemcpy(h_C, d_C, bytes, cudaMemcpyDeviceToHost);

  std::cout << "GPU : " << h_C[0] << std::endl; 
//  std::cout << "GPU : " << h_C[1] << std::endl; 
  std::cout << "GPU time : " << milliseconds << "ms" << std::endl; 

  cudaFree(d_A);
  cudaFree(d_B);
  cudaFree(d_C);

  delete[] h_A;
  delete[] h_B;
  delete[] h_C;

  cudaEventDestroy(start);
  cudaEventDestroy(stop);

  return 0;
}
