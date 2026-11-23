---
layout: ../../layouts/BlogLayout.astro
title: SchorleI
long_title: Schorle - Implementing Ozaki I scheme on Apple GPUs
date: 2026-11-01
---
Recent advances in the LLM quantization lead to the rise of new class of the accelerator units - low precision
matrix mulitplication arrays. At the same time, the double-precision performance of the GPUs is no longer considered 
a priority for the manufacturers. Hence, a new emerging paradigm in the world of HPC is double precision 
emulation utilizing low-precision operations. In this post I present a simple and efficient matrix multiplication 
of the double precision matrixes using emulated int8 x int8 calculations on the Apple GPU (M5+) (Ozaki Scheme I).
I demonstrate that the emulated multiplications on the GPU can lead to 2x improvments over the already fast
SME (scallable matrix extension) matrix multiplication on the CPU.

#### Introduction
Scientific/Engineering applications that are very common in the HPC space require double precision just to make 
the simulations stable. At the same time, most of the GPUs are concerned about graphics
that can be done in the single precision. Hence, double-precision performance is considered a "premium" that requires
a datacenter-class compute (for NVIDIA products that is V100/A100/H100+). Double-precision units require
additional circuits that are expensive to manufacture and eat up the space on the 
die competing for other resources.
At the same time, we observe a rapid rise in the AI/ML space of the compute,s where lower precision calculations 
are prefered. Those can include float16 units, float8/int8, or even float4 ones, each requiring more space on the dies.
Hence, the performance of the float64 units on the datacenter units starts to shrink is some cases
(H100 -> B100 transition reduces float64 performance in favour of the low-precision math).

Due to this fact, a new trend emerged where the double-precision calculations is emulated on the low-precision units.
Low precision calculations require more distinctive operations (sometimes 30-50x more). However, for new 
GPUs int8 operations can be much faster than that. For a B100 GPU int8 operations are roughly 100x faster compared to 
float64 multiplication. On B300 the FP64 tensor units were sacrificed for the low-precision tensor cores rising this
ratio to 200-300x. Hence, one can expect that for a B100 GPU emulation can be 2-3x faster compared to the native 
calculations. One of the first algorightms to efficiently utilize
lower precision units to achieve such speedups was a Ozaki scheme (version I published in 2013).

#### HPC on Apple silicon
In 2020 Apple launched it's own line of processors for the consumer market starting with the M1 chip. Those chips
are ARM based and belong to the family of the System-on-chip (SoC) architectures. This means that on one piece of silicon
there is CPU, GPU, NPU, memory, and everything else. Moreover, the memory is unified so both CPU and GPU can access
the same memory without copying. Such solutions are usually reserved for datacenter-class accelerators like Grace-Blackwell
systems (where GPU and CPU share unified memory spaces but copying occure behind the scenes as GPU uses
HBM and CPU uses LPDDR5)
or MI300A from AMD (where everythign uses HBM). On Apple systems unified memory allows all components to get really 
high memory bandwidth between all elements, streamlining execution. From this point onward, I will describe the architecture of
the M5 chip used to benchmark this implementation. Here I use M5 Pro chip in Macbook Pro with 48 GB of RAM, 6+12 CPU cores 
(high-performance + efficient cores), 20 core GPU. Laptop is also equipped with the NPU but I will skip it in 
the consideration as it is hard to program and useless for this particular project. All components share 300 GB/s 
DDR5 memory.

Apple M5 CPU is a fifth generation of the ARM-based CPUs from Apple. Those processors share many architectural 
properties with other high-performance ARM cores like Neoverse V1/V2 with 128 byte NEON registers.
However, for the first time we also have SME engine (scallable matrix extension). This special piece of 
hardware is like SIMD for matrices, a specialized unit that apply one instruction on the 2D tile in single cycle.
In the Apple M5 case the register is 512 bytes wide
(matching AVX-512 from AMD/Intel CPUs). The main element is ZA, a 4kB vector registry that can be used 
to multiply 8 x 8 float64 tile in one cycle. This very fast speed of the SME can be also leveraged for 
low-precision multiplication. However, it is not as fast as the GPU low precision.

Apple M5 GPU also recived upgrades from the previous CPUs. This time each core (20 in my case) recives
a dedicated matrix multiplication unit that resambles tensor core on the NVIDIA GPU. This fact alone makes a GPU
a best unit for high-performance low-precision matrix multiplication. Hence, in this implemementation I will target GPU
for the accelerated int8 x int8 multiplication path. Moreover, contrary to the NPU the GPU has a nice way to program 
it with the metal framework that allows to use CUDA-like kernel language to implement all the operations.



#### Ozaki I scheme
The idea of the Ozaki scheme is very simple. Let's consider a simple school-type multiplciation of 
the 2-digit number $AB$ and $CD$. The result is $100AC + 10(AD+BC) + BD$. We can express multiplication of 
two 2-digit numbers with $2^2$ operations that are based on one digit ($AC$, $AD$, $BC$, $BD$).
In the same way we can split two float64 numbers into
$S$ different int8 numbers and multiply them with $S^2$ operations. Float64 numbers have 1 bit for a sign, 11 for the 
exponent and 52 for the precision. Some can say that this perfect, we can multiply two float64 values by adding the exponents
and spliting precision bits into 7 chunks, each of 7 bit (first bit out of 8 representing sign of the number),
and multiply in int8 precision.
This whole procedure however would not work on matrices in general. Now let's explain why.

Let's say that we have matrix $A$ and $B$ that we want to multiply. Most of the numbers in each of those matrices
do not share the exponent, the exponent may vary. Let's consider a simplified example of three float16 numbers. 
We expect that with 11 significant bits we should be able to pack all numbers up into two 8 bit int8 registers.
Let's investigate how those numbers look like in the bit format.
![Three float16 numbers, each with its own exponent](schorleI_images/ozaki_fp16_1_numbers.svg)
In order to allign all numbers to the common scale we select the biggest numbers and shift the precision bits for all 3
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
This reduces number of multiplciations to $S(S+1)/2$.

Of course there are multiple problems in this situation that we need to take care of. First of all, as in the "school"
multiplication there are cases when multiplication overflows what we cannot store in int8,
and we need to carry this information to the next block.
We deal with this problem performing int8 x int8 -> int32 multiplications (int8 multiplications
with accumulation in the int32 precision). This effectivelly solves our problems with the scheme. Hence, we can separate whole
algorithm into following steps

1. For each row in $A$ and column in $B$ find the maximum exponent $E_{max}$,
2. decompose each row in $A$ and column in $B$ into $S$ segments alligned to the maximum exponent in each row/column,
3. multiply decomposed matrices $Q_A$ and $Q_B$ in int8 precision to obtain $Q_C$ (accumulated in int32).
4. accumulate chunks from $Q_C$ into final float64 x float64 matrix.


#### Implementation on Apple M5
To estimate the rough speedup we can get from the Ozaki scheme over the ideal matrix multiplication on SME we 
need to calculate the speed that can be achieved. The rough estimate of the float64 speed on SME is 
[500 GFLOPS](https://scalable.uni-jena.de/opt/sme/micro.html) per cluster.
At the same time the int8 speed should be around 55 TFLOPS. This gives use roughly 96x speedup. At the same time
for $S=8$ we need 36x of int8 over float64 operations. Hence, 2-3x speedup for the matrix multiplication is expected.

Metal framework does not allow one to use float64 data format. Instead, one can use uint2 format, a vector of two int32 numbers 
that sum up to the int64 that has size eqal to float64. Implementation uses roughly 4 kernels, each one representing one 
stage on the list of steps in the previous paragraph. Kernels are benchmarked individually and evaluated on the basis 
of how much bandwidth the kernel consumes (in case of maximum, decomposition and acceleration), or the basis of compute (for
int8 x int8 memory multiplication). Implementation can be found in this [github repository](https://github.com/Wesenheit/schorle).

In oder to simulate the data in the matrices with different scales (exponents) a standard formula is used

$$
A_{ij} = \left(U_{ij} - \tfrac{1}{2}\right)\cdot \exp\!\left(\varphi\, Z_{ij}\right),
\qquad U_{ij} \sim \mathcal{U}(0,1),\quad Z_{ij} \sim \mathcal{N}(0,1).
$$
where $U$ and $Z$ are variables from standard uniform and standard normal distributions. $\varphi$ is a measure of variation
in the exponents and the benchmarks will be performed for $\varphi = 2,4,6$.


##### M5 Pro CPU
The reference implemnetation of the M5 float64 x float64 uses SME via the Accelerate framework. For matrix multiplication
with a size of $4096 \times 4096$ takes $240$ms giving us roughly $570$GFLOPS for the CPU. Calculations have a warmup
of three times and are repeated 20 times with a median for a point estimate. This is roughly 1/4 of the compute that is available
from the float32 calculations. This is still very low for a high-performance compute. 6-years old Ryzen 9 5950x is able to 
put ideally 1.0 TFLOPS (with 0.75 realistic), while modern Threadipper processors can put more than 5 TFLOPS of compute. However,
during the test only 20W of CPU power. Hence, one obtains 30 GFLOPS/W. This is impossible to achieve for other CPUS that saturate much
lower at roughly 10 GFLOPS/W.


##### M5 Pro GPU
Int8 x int8 kernels are launched from the metal kernel in sizes of 256x128 to saturate the matrix multiplication units.
For the same size of the matrices as in the CPU test Ozaki scheme calculations are performed for different amount 
of slices startin with 2 and ending up with 16. Following table contains the results of the becnchmark with 
each kernel benchmarked on its own.

| stage                  |       S=2 |       S=4 |       S=6 |       S=8 |      S=10 |      S=12 |      S=14 |      S=16 |
| :---                   |      ---: |      ---: |      ---: |      ---: |      ---: |      ---: |      ---: |      ---: |
| Max exponent row (A) \[ms\]|      0.55 |      0.56 |      0.56 |      0.56 |      0.56 |      0.59 |      0.64 |      0.60 |
| Max exponent column (B) \[ms\]|      0.46 |      0.46 |      0.46 |      0.46 |      0.47 |      0.56 |      0.54 |      0.57 |
| split_int8 (A) \[ms\]      |      0.60 |      0.74 |      0.91 |      1.08 |      1.28 |      1.54 |      1.76 |      2.02 |
| split_int8 (B) \[ms\]       |      0.62 |      0.75 |      0.91 |      1.08 |      1.27 |      1.47 |      1.67 |      1.86 |
| gemm_level_int8 \[ms\]      |      7.27 |     25.80 |     57.70 |    102.53 |    162.27 |    234.77 |    337.40 |    434.55 |
| accumulate_fp64 \[ms\]      |      0.99 |      1.47 |      1.97 |      2.46 |      2.93 |      3.38 |      3.86 |      4.32 |
| other \[ms\] |      0.46 |      0.97 |      1.49 |      2.02 |      2.54 |      3.06 |      3.60 |      4.12 |
| **sum**                |     10.96 |     30.76 |     64.00 |    110.18 |    171.33 |    245.37 |    349.47 |    448.05 |

| summary                |       S=2 |       S=4 |       S=6 |       S=8 |      S=10 |      S=12 |      S=14 |      S=16 |
| :---                   |      ---: |      ---: |      ---: |      ---: |      ---: |      ---: |      ---: |      ---: |
| `compute()` wall [ms]  |     11.19 |     31.13 |     65.02 |    112.47 |    174.65 |    256.86 |    342.45 |    445.76 |
| gemm share [%]         |      54.8 |      76.7 |      85.2 |      89.0 |      91.4 |      93.0 |      94.3 |      95.2 |
| fp64 GFLOPS            |   12279.0 |    4415.5 |    2113.8 |    1222.0 |     786.9 |     535.1 |     401.3 |     308.3 |
| int8 GEMMs             |         3 |        10 |        21 |        36 |        55 |        78 |       105 |       136 |
| gemm int8 TOPS         |      56.4 |      52.8 |      50.1 |      46.7 |      45.8 |      44.1 |      43.3 |      43.4 |

What is evident from the initial investigation is that the majority of the time is spend for the int8 multiplication.
int8 x int8 calculations top out at around 45 TFLOPS. Calculations on the GPU start to fall behind the CPU for S=12 and go 
down with increasing S. Hence, the computations are faster only when $S<12$. What about the numerical acccuracy?
Let's look into the error for the differnt $\varphi$ values.

|   $\varphi$ | method                   |  time [ms] |   GFLOPS |     vs CPU |      err |
|  ---: | :---                     |       ---: |     ---: |       ---: |     ---: |
|     2 | Accelerate dgemm (CPU)   |     237.25 |    579.3 |      1.00x |      ref |
|     -- | Ozaki int8 S=8 (GPU)     |     110.18 |   1247.4 |      2.15x | 3.70e-11 |
|     -- | Ozaki int8 S=10 (GPU)    |     170.70 |    805.1 |      1.39x | 1.28e-14 |
|    -- | Ozaki int8 S=12 (GPU)    |     244.90 |    561.2 |      0.97x | 1.28e-14 |
|     4 | Accelerate dgemm (CPU)   |     247.93 |    554.3 |      1.00x |      ref |
|     -- | Ozaki int8 S=8 (GPU)     |     110.18 |   1247.4 |      2.25x | 1.34e-06 |
|     -- | Ozaki int8 S=10 (GPU)    |     172.10 |    798.6 |      1.44x | 1.89e-10 |
|     -- | Ozaki int8 S=12 (GPU)    |     246.38 |    557.8 |      1.01x | 3.93e-14 |
|     6 | Accelerate dgemm (CPU)   |     247.70 |    554.9 |      1.00x |      ref |
|     -- | Ozaki int8 S=8 (GPU)     |     110.50 |   1243.8 |      2.24x | 9.63e-03 |
|     -- | Ozaki int8 S=10 (GPU)    |     171.02 |    803.7 |      1.45x | 5.29e-06 |
|     -- | Ozaki int8 S=12 (GPU)    |     245.50 |    559.8 |      1.01x | 2.12e-09 |

#### Conclusions
From the results we can clearly see that the Ozaki scheme can be even 2.2x faster compared to the CPU implementation.
However, using S=8 elements gives a huge error for the matrices with different scales, for $\varphi = 6$ error ballons to
$1e-2$ which is unacceptable for the floating point calculations. At $S=12$ we have the most stable computation but the speed of the
calculations falls back to the reference CPU implementation (while consuming more power). Hence, using Ozaki scheme on the Apple M5
can be quite risky. Nevertherless, if the matrice entries are not that different in scale 2.2x speedup is massive and also translates to
1.46x GFLOPS/W increase landing at 45 GFLOPS/W (roughly). For the reference, [Green 500 supercomputer list](https://top500.org/lists/green500/2026/06/)
contains entries with more than 70 GFLOPS/W so we are far away from reaching anything competative (this also include networking power
and other!). 

There are also better schemes for the floating point computation that can outperform our Ozaki I scheme. Ozaki II scheme uses
chinease reminder theorem (CRT) to combine chunks in a faster way. While the Ozaki I scheme scale with S quadratically, the Ozaki II
scheme has a linear growth of the elements with $S$. Hence, it can lead to even greater speedups at even greater numerical precision.


#### Acknowledgments
Results presented in the post were obtained on the M5 Pro provided to me by the ELLIS institute.
