push   rbp
mov    rbp,rsp
cmp    rdx,0x80
jae    100310f <sm_manhattan_f32+0x6f>
vxorps xmm2,xmm2,xmm2
xor    ecx,ecx
vxorps xmm1,xmm1,xmm1
vxorps xmm3,xmm3,xmm3
vxorps xmm0,xmm0,xmm0
mov    rax,rcx
or     rax,0x10
cmp    rax,rdx
ja     100325f <sm_manhattan_f32+0x1bf>
vbroadcastss zmm4,DWORD PTR [rip+0xffffffffffffd25b]        # 1000334 <__anon_3760+0x24>
nop    DWORD PTR [rax+0x0]
vmovups zmm5,ZMMWORD PTR [rdi+rcx*4]
vsubps zmm5,zmm5,ZMMWORD PTR [rsi+rcx*4]
vandps zmm5,zmm5,zmm4
vaddps zmm0,zmm5,zmm0
lea    rax,[rcx+0x10]
add    rcx,0x20
cmp    rcx,rdx
mov    rcx,rax
jbe    10030e0 <sm_manhattan_f32+0x40>
jmp    1003262 <sm_manhattan_f32+0x1c2>
vxorps xmm0,xmm0,xmm0
xor    ecx,ecx
vbroadcastss zmm3,DWORD PTR [rip+0xffffffffffffd215]        # 1000334 <__anon_3760+0x24>
vxorps xmm2,xmm2,xmm2
vxorps xmm4,xmm4,xmm4
vxorps xmm5,xmm5,xmm5
vxorps xmm6,xmm6,xmm6
vxorps xmm7,xmm7,xmm7
vxorps xmm1,xmm1,xmm1
vxorps xmm8,xmm8,xmm8
nop    DWORD PTR [rax+0x0]
mov    rax,rcx
vmovups zmm9,ZMMWORD PTR [rdi+rcx*4]
vmovups zmm10,ZMMWORD PTR [rdi+rcx*4+0x40]
vmovups zmm11,ZMMWORD PTR [rdi+rcx*4+0x80]
vmovups zmm12,ZMMWORD PTR [rdi+rcx*4+0xc0]
vsubps zmm9,zmm9,ZMMWORD PTR [rsi+rcx*4]
vandps zmm9,zmm9,zmm3
vaddps zmm0,zmm9,zmm0
vsubps zmm9,zmm10,ZMMWORD PTR [rsi+rcx*4+0x40]
vandps zmm9,zmm9,zmm3
vaddps zmm5,zmm9,zmm5
vsubps zmm9,zmm11,ZMMWORD PTR [rsi+rcx*4+0x80]
vandps zmm9,zmm9,zmm3
vsubps zmm10,zmm12,ZMMWORD PTR [rsi+rcx*4+0xc0]
vaddps zmm6,zmm9,zmm6
vandps zmm9,zmm10,zmm3
vmovups zmm10,ZMMWORD PTR [rdi+rcx*4+0x100]
vsubps zmm10,zmm10,ZMMWORD PTR [rsi+rcx*4+0x100]
vaddps zmm7,zmm9,zmm7
vandps zmm9,zmm10,zmm3
vmovups zmm10,ZMMWORD PTR [rdi+rcx*4+0x140]
vsubps zmm10,zmm10,ZMMWORD PTR [rsi+rcx*4+0x140]
vaddps zmm1,zmm9,zmm1
vandps zmm9,zmm10,zmm3
vmovups zmm10,ZMMWORD PTR [rdi+rcx*4+0x180]
vsubps zmm10,zmm10,ZMMWORD PTR [rsi+rcx*4+0x180]
vaddps zmm8,zmm9,zmm8
vandps zmm9,zmm10,zmm3
vmovups zmm10,ZMMWORD PTR [rdi+rcx*4+0x1c0]
vsubps zmm10,zmm10,ZMMWORD PTR [rsi+rcx*4+0x1c0]
vaddps zmm4,zmm9,zmm4
vandps zmm9,zmm10,zmm3
vaddps zmm2,zmm9,zmm2
add    rcx,0x80
add    rax,0x100
cmp    rax,rdx
jbe    1003140 <sm_manhattan_f32+0xa0>
vaddps zmm5,zmm5,zmm8
vaddps zmm3,zmm6,zmm4
vaddps zmm2,zmm7,zmm2
vaddps zmm2,zmm5,zmm2
mov    rax,rcx
or     rax,0x10
cmp    rax,rdx
jbe    10030cf <sm_manhattan_f32+0x2f>
mov    rax,rcx
vaddps zmm0,zmm1,zmm0
vaddps zmm0,zmm3,zmm0
vaddps zmm0,zmm2,zmm0
vextractf64x4 ymm1,zmm0,0x1
vaddps zmm0,zmm0,zmm1
vextractf128 xmm1,ymm0,0x1
vaddps xmm0,xmm0,xmm1
vshufpd xmm1,xmm0,xmm0,0x1
vaddps xmm0,xmm0,xmm1
vmovshdup xmm1,xmm0
vaddss xmm0,xmm0,xmm1
mov    rcx,rax
sub    rcx,rdx
jae    1003347 <sm_manhattan_f32+0x2a7>
mov    r8d,edx
sub    r8d,eax
and    r8d,0x3
je     10032da <sm_manhattan_f32+0x23a>
vbroadcastss xmm1,DWORD PTR [rip+0xffffffffffffd077]        # 1000334 <__anon_3760+0x24>
nop    DWORD PTR [rax]
vmovss xmm2,DWORD PTR [rdi+rax*4]
vsubss xmm2,xmm2,DWORD PTR [rsi+rax*4]
vandps xmm2,xmm2,xmm1
vaddss xmm0,xmm2,xmm0
inc    rax
dec    r8
jne    10032c0 <sm_manhattan_f32+0x220>
cmp    rcx,0xfffffffffffffffc
ja     1003347 <sm_manhattan_f32+0x2a7>
vbroadcastss xmm1,DWORD PTR [rip+0xffffffffffffd04b]        # 1000334 <__anon_3760+0x24>
nop    DWORD PTR [rax+0x0]
vmovss xmm2,DWORD PTR [rdi+rax*4]
vmovss xmm3,DWORD PTR [rdi+rax*4+0x4]
vsubss xmm2,xmm2,DWORD PTR [rsi+rax*4]
vandps xmm2,xmm2,xmm1
vaddss xmm0,xmm2,xmm0
vsubss xmm2,xmm3,DWORD PTR [rsi+rax*4+0x4]
vmovss xmm3,DWORD PTR [rdi+rax*4+0x8]
vsubss xmm3,xmm3,DWORD PTR [rsi+rax*4+0x8]
vandps xmm2,xmm2,xmm1
vandps xmm3,xmm3,xmm1
vaddss xmm2,xmm3,xmm2
vaddss xmm0,xmm2,xmm0
vmovss xmm2,DWORD PTR [rdi+rax*4+0xc]
vsubss xmm2,xmm2,DWORD PTR [rsi+rax*4+0xc]
vandps xmm2,xmm2,xmm1
vaddss xmm0,xmm2,xmm0
add    rax,0x4
cmp    rdx,rax
jne    10032f0 <sm_manhattan_f32+0x250>
vxorps xmm0,xmm0,DWORD BCST [rip+0xffffffffffffcfdf]        # 1000330 <__anon_3760+0x20>
pop    rbp
vzeroupper
ret
cs nop WORD PTR [rax+rax*1+0x0]
