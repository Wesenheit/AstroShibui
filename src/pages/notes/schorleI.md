---
layout: ../../layouts/BlogLayout.astro
title: SchorleI
long_title: Implementing Ozaki I scheme on Apple GPUs
date: 2026-12-06
---
In this post I present a simple and efficient emulated matrix multiplication 
of the double precision matrices using int8 x int8 calculations on the Apple GPU (M5+) (Ozaki Scheme I).
I demonstrate that the emulated multiplications on the GPU can lead to 2.6x improvements over the
already fast matrix multiplication on the CPU.
Implementation can be found in this [github repository](https://github.com/Wesenheit/schorle) (**blog_v1** branch ).

#### Introduction
Scientific/Engineering applications that are very common in the HPC space require double precision just to make 
the simulations stable. At the same time, most of the GPUs are concerned about graphics
that can be done in the single precision. Hence, double-precision performance is considered a "premium" that requires
a datacenter-class compute (for NVIDIA products that is V100/A100/H100+). Double-precision units require
additional circuits that are expensive to manufacture and eat up the space on the 
die competing for other resources.
At the same time, we observe a rapid rise in the AI/ML space of the compute, where lower precision calculations 
are preferred. Those can include float16 units, float8/int8, or even float4 ones, each requiring more space on the dies.
Hence, the performance of the float64 units on the datacenter units starts to shrink is some cases
(H100 -> B100 transition reduces float64 performance in favour of the low-precision math).

Due to this fact, a new trend emerged where the double-precision calculations is emulated on the low-precision units.
Low precision calculations require more distinctive operations (sometimes 30 - 50 times more). However, for new 
GPUs int8 operations can be much faster than that. For a B100 GPU int8 operations are roughly 100x faster compared to 
float64 multiplication. On B300 the FP64 tensor units were sacrificed for the low-precision tensor cores rising this
ratio to 200 - 300. Hence, one can expect that for a B100 GPU emulation can be 2 - 3 times faster compared to the native 
calculations. One of the first algorithms to efficiently utilize
lower precision units to achieve such speedups was the Ozaki scheme (version I published in 2013).




#### Ozaki I scheme
The idea of the Ozaki scheme is very simple. Let's consider a simple school-type multiplication of 
the 2-digit numbers $AB$ and $CD$. The result is $100AC + 10(AD+BC) + BD$. We can express multiplication of 
two 2-digit numbers with $2^2$ operations that are based on one digit ($AC$, $AD$, $BC$, $BD$).
In the same way we can split two float64 numbers into
$S$ different int8 numbers and multiply them with $S^2$ operations. Float64 numbers have 1 bit for a sign, 11 for the 
exponent and 52 for the precision. Some can say that this perfect, we can multiply two float64 values by adding the exponents
and splitting precision bits into 8 chunks, each of 7 bit (first bit out of 8 representing sign of the number),
and multiply in int8 precision.
This whole procedure however would not work on matrices in general. Now let's explain why.

Let's say that we have matrix $A$ and $B$ that we want to multiply. Most of the numbers in each of those matrices
do not share the exponent, the exponent may vary. Let's consider a simplified example of three float16 numbers. 
We expect that with 11 significant bits we should be able to pack all numbers up into two 8 bit int8 registers.
Let's investigate how those numbers look like in the bit format.
![Three float16 numbers, each with its own exponent](schorleI_images/ozaki_fp16_1_numbers.svg)
In order to align all numbers to the common scale we select the biggest numbers and shift the precision bits for all 3
to make them all up to the same scale. This gives us chunking into 3 int8 numbers.
![Shifted to a shared exponent and cut into int8 chunks](schorleI_images/ozaki_fp16_2_common_exponent.svg)
One can ask what is the minimal number of chunks that are required to cover ideally all elements. This of course
depends on the variance in exponents for elements in the matrices. However, we can explicitly rely on the fact 
that the last chunks in int8 precision carry least information. Hence, it is usually safe to remove last elements.
In this particular example instead of two chunks for float16 we used three. In the same manner float64 decomposition 
that would require 7 chunks can on average need 8, 10 or even 12 depending on the distribution of elements in the matrix.

With this int8 decomposition in mind we can write that we have decomposed matrices $A$ and $B$ with dimensions $N\times K$ and 
$K \times N$ into $Q_A$ and $Q_B$ with dimensions $N\times K \times S$ and $K \times N\times S$. Let's say 
that we seek matrix $C=AB$ that has size $N\times M$ and decomposition $Q_C$ with size $N\times M\times S$.
We can obtain decomposition $Q_C$ with simple math

$$
Q_{C_{ij0}} = \sum_k Q_{A_{ik0}} Q_{B_{kj0}}
$$
$$
Q_{C_{ij1}} = \sum_k Q_{A_{ik1}} Q_{B_{kj0}} +\sum_k Q_{A_{ik0}} Q_{B_{kj1}}
$$
$$
Q_{C_{ij2}} = \sum_k Q_{A_{ik2}} Q_{B_{kj0}} +\sum_k Q_{A_{ik1}} Q_{B_{kj1}}+\sum_k Q_{A_{ik0}} Q_{B_{kj2}}
$$
$$
\dots
$$
In other words, to obtain the decomposition of $Q_C$ at the level $k$ out of $S$ we need to sum $k+1$ different
sums of $Q_A$ and $Q_B$. In total we have $S^2$ operations. However, this is usually to much and we do not need that many sums.
This corresponds to the "triangular" multiplication. In the case of $S=2$ it means we do two operations.
$$
Q_{C_{ij0}} = \sum_k Q_{A_{ik0}} Q_{B_{kj0}},
$$
$$
Q_{C_{ij1}} = \sum_k Q_{A_{ik1}} Q_{B_{kj0}} +\sum_k Q_{A_{ik0}} Q_{B_{kj1}},
$$
but omit that last one
$$
Q_{C_{ij2}} = \sum_k Q_{A_{ik1}} Q_{B_{kj1}},
$$
as it does not carry that much information anyway and we can represent our $Q_C$ also in two chunks instead of $3$.
This reduces number of multiplication to $S(S+1)/2$.

Of course there are multiple problems in this situation that we need to take care of. First of all, as in the "school"
multiplication there are cases when multiplication overflows what we cannot store in int8,
and we need to carry this information to the next block.
We deal with this problem performing int8 x int8 -> int32 multiplications (int8 multiplications
with accumulation in the int32 precision). This effectively solves our problems with the scheme. Hence, we can separate whole
algorithm into following steps

1. For each row in $A$ and column in $B$ find the maximum exponent $E_{max}$,
2. decompose each row in $A$ and column in $B$ into $S$ segments aligned to the maximum exponent in each row/column,
3. multiply decomposed matrices $Q_A$ and $Q_B$ in int8 precision to obtain $Q_C$ (accumulated in int32).
4. accumulate chunks from $Q_C$ into final float64 x float64 matrix.

In order to simulate the data in the matrices with different scales (exponents) a standard formula is used

$$
A_{ij} = \left(U_{ij} - \tfrac{1}{2}\right)\cdot \exp\!\left(\varphi\, Z_{ij}\right),
\qquad U_{ij} \sim \mathcal{U}(0,1),\quad Z_{ij} \sim \mathcal{N}(0,1).
$$
where $U$ and $Z$ are variables from standard uniform and standard normal distributions. $\varphi$ is a measure of variation
in the exponents and the benchmarks will be performed for $\varphi = 2,4,6$.


#### HPC on Apple Silicon
In 2020 Apple launched its own line of processors for the consumer market starting with the M1 chip. Those chips
are ARM based and belong to the family of the System-on-chip (SoC) architectures. This means that on one piece of silicon
there is CPU, GPU, NPU, memory, and everything else. Moreover, the memory is unified so both CPU and GPU can access
the same memory without copying.
From this point onward, I will describe the architecture of
the M5 chip used to benchmark this implementation. Here I use M5 Pro chip in MacBook Pro with 48 GB of RAM, 6+12 CPU cores 
(high-performance + efficient cores), 20 core GPU. Laptop is also equipped with the NPU but I will skip it in 
the consideration as it is hard to program and useless for this particular project. All components share 300 GB/s 
DDR5 memory.


##### M5 Pro CPU
Apple M5 CPU is a fifth generation of the ARM-based CPUs from Apple. Those processors share many architectural 
properties with other high-performance ARM cores like Neoverse V1/V2 with 128 byte NEON registers.
However, for the first time we also have SME engine (scalable matrix extension). This special piece of 
hardware is like SIMD for matrices, a specialized unit that apply one instruction on the 2D tile in single cycle.
In the Apple M5 case the register is 512 bytes wide
(matching AVX-512 from AMD/Intel CPUs). The main element is ZA, a 4kB vector registry that can be used 
to multiply 8 x 8 float64 tile in one cycle. This very fast speed of the SME can be also leveraged for 
low-precision multiplication. However, it is not as fast as the GPU low precision.

The reference implementation of the float64 x float64 on the M5 CPU uses SME via the Accelerate framework. For matrix multiplication
with a size of $4096 \times 4096$ takes $260$ms, giving us roughly $530$ GFLOPS for the CPU. Calculations have a warm up
of three times and are repeated 20 times with a median for a point estimate. This is roughly 1/4 of the compute that is available
from the float32 calculations. This is still very low for a high-performance compute. 6-years old Ryzen 9 5950x is able to 
put ideally 1.0 TFLOPS (with 0.75 realistic), while modern Threadripper processors can put more than 5 TFLOPS of compute. However,
during the test only 20W of CPU power is utilized. Hence, one obtains 30 GFLOPS/W. This is impossible to achieve for other CPUS that saturate much
lower at roughly 10 GFLOPS/W.


##### M5 Pro GPU
Apple M5 GPU also received upgrades from the previous CPUs. This time each core (20 in my case) receives
a dedicated matrix multiplication unit that resembles tensor core on the NVIDIA GPU. This fact alone makes a GPU
a best unit for high-performance low-precision matrix multiplication. Hence, in this implementation I will target GPU
for the accelerated int8 x int8 multiplication path. Moreover, contrary to the NPU the GPU has a nice way to program 
it with the metal framework that allows one to use CUDA-like kernel language to implement all the operations.
Unfortunately the GPU lacks float64/int64 format. Hence, the uint2 format needs to be used (vector of two int32 values).

Int8 x int8 kernels are launched from the metal kernel in sizes of 256x128 to saturate the matrix multiplication units.
For the same size of the matrices as in the CPU test Ozaki scheme calculations are performed for different amount 
of slices, starting with 2 and ending up with 16. Following table contains the results of the benchmark with 
each kernel benchmarked separately. 

| stage                  |       S=2 |       S=4 |       S=6 |       S=8 |      S=10 |      S=12 |      S=14 |      S=16 |
| :---                   |      ---: |      ---: |      ---: |      ---: |      ---: |      ---: |      ---: |      ---: |
| other [ms]             |      0.48 |      0.98 |      1.49 |      2.02 |      2.54 |      3.06 |      3.59 |      4.12 |
| strip_max_row [ms]     |      0.53 |      0.55 |      0.56 |      0.56 |      0.56 |      0.70 |      0.59 |      0.74 |
| strip_max_column[ms]   |      0.47 |      0.47 |      0.47 |      0.56 |      0.47 |      0.98 |      0.97 |      0.98 |
| split_int8 (A) [ms]    |      0.61 |      0.75 |      0.99 |      1.63 |      1.63 |      2.41 |      2.72 |      2.88 |
| split_int8 (B) [ms]    |      0.62 |      0.76 |      0.92 |      1.13 |      1.27 |      1.48 |      1.68 |      1.83 |
| gemm_level_int8 [ms]   |      7.25 |     24.86 |     52.80 |     90.29 |    137.59 |    194.84 |    261.64 |    337.19 |
| accumulate_fp64 [ms]   |      0.99 |      1.47 |      1.96 |      2.45 |      2.91 |      3.38 |      3.85 |      4.31 |
| **sum**         [ms]   |     10.94 |     29.83 |     59.20 |     98.65 |    146.98 |    206.85 |    275.04 |    352.06 |

| summary                |       S=2 |       S=4 |       S=6 |       S=8 |      S=10 |      S=12 |      S=14 |      S=16 |
| :---                   |      ---: |      ---: |      ---: |      ---: |      ---: |      ---: |      ---: |      ---: |
| wall [ms]              |     11.13 |     29.95 |     59.48 |     99.27 |    148.00 |    207.26 |    275.30 |    353.29 |
| gemm share [%]         |      66.3 |      83.3 |      89.2 |      91.5 |      93.6 |      94.2 |      95.1 |      95.8 |
| fp64 GFLOPS|   12345.3 |    4589.6 |    2310.5 |    1384.5 |     928.6 |     663.1 |     499.2 |     389.0 |
| int8 GEMMs             |         3 |        10 |        21 |        36 |        55 |        78 |       105 |       136 |
| gemm int8 TOPS         |      56.8 |      55.3 |      54.7 |      54.8 |      54.9 |      55.0 |      55.2 |      55.4 |

What is evident is that the majority of the time is spend for the int8 multiplications.
int8 x int8 gemm calculations top out at around 55 TFLOPS, very close to the rough maximum of 60 TFLOPS.
What about the numerical accuracy of the Ozaki I scheme?
Let's look into the error for the different $\varphi$ values.

|   $\varphi$ | method                   |  time [ms] |   GFLOPS |     vs CPU |      err |
|  ---: | :---                     |       ---: |     ---: |       ---: |     ---: |
|     2 | Accelerate dgemm (SME)   |     259.31 |    530.0 |      1.00x |      ref |
|    -- | Ozaki int8 S=8 (GPU)     |      99.52 |   1381.1 |      2.61x | 3.70e-11 |
|    -- | Ozaki int8 S=10 (GPU)    |     148.36 |    926.4 |      1.75x | 1.28e-14 |
|    -- | Ozaki int8 S=12 (GPU)    |     207.93 |    661.0 |      1.25x | 1.28e-14 |
|     4 | Accelerate dgemm (SME)   |     260.77 |    527.1 |      1.00x |      ref |
|    -- | Ozaki int8 S=8 (GPU)     |      99.63 |   1379.5 |      2.62x | 1.34e-06 |
|    -- | Ozaki int8 S=10 (GPU)    |     149.02 |    922.3 |      1.75x | 1.89e-10 |
|    -- | Ozaki int8 S=12 (GPU)    |     207.71 |    661.7 |      1.26x | 3.93e-14 |
|     6 | Accelerate dgemm (SME)   |     270.76 |    507.6 |      1.00x |      ref |
|    -- | Ozaki int8 S=8 (GPU)     |     100.05 |   1373.7 |      2.71x | 9.63e-03 |
|    -- | Ozaki int8 S=10 (GPU)    |     148.70 |    924.3 |      1.82x | 5.29e-06 |
|    -- | Ozaki int8 S=12 (GPU)    |     207.93 |    661.0 |      1.30x | 2.12e-09 |

#### Conclusions
From the results we can clearly see that the Ozaki scheme can be even 2.6x faster compared to the CPU implementation.
However, using S=8 elements gives a huge error for the matrices with different scales, for $\varphi = 6$ error balloons to
$1e-2$ which is unacceptable for the floating point calculations. At $S=12$ we have the most stable computation but the speed of the
calculations is only $1.3$ times the CPU reference. Hence, using Ozaki scheme on the Apple M5
can be quite risky. Nevertheless, if the matrix entries are not that different in scale 2.6x speedup is massive and
lands at 50 GFLOPS/W (roughly, after heavy load GPU tends to throttle). For the reference, [Green 500 supercomputer list](https://top500.org/lists/green500/2026/06/)
contains entries with more than 70 GFLOPS/W so we are far away from reaching anything competitive (this also include networking power
and other!). 

There are also better schemes for the floating point computation that can outperform our Ozaki I scheme. Ozaki II scheme uses
Chinese reminder theorem (CRT) to combine chunks in a faster way. While the Ozaki I scheme scale with S quadratically, the Ozaki II
scheme has a linear growth of the elements with $S$. Hence, it can lead to even greater speedups at even greater numerical precision.


#### Acknowledgments
Results presented in the post were obtained on the M5 Pro provided to me by the ELLIS institute.
