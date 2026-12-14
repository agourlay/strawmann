push   rbp
mov    rbp,rsp
mov    rcx,rdx
mov    rdx,rsi
mov    rsi,rcx
pop    rbp
jmp    1003500 <dist.l2_f32.Euclid(16,8).call>
data16 data16 data16 data16 data16 cs nop WORD PTR [rax+rax*1+0x0]
data16 data16 data16 data16 data16 cs nop WORD PTR [rax+rax*1+0x0]
data16 data16 data16 data16 data16 cs nop WORD PTR [rax+rax*1+0x0]
nop    DWORD PTR [rax]

<dist.l2_f32.Euclid(16,8).call>:
push   rbp
mov    rbp,rsp
cmp    rsi,0x80
jae    1003534 <dist.l2_f32.Euclid(16,8).call+0x34>
vxorps xmm2,xmm2,xmm2
xor    ecx,ecx
vxorps xmm1,xmm1,xmm1
vxorps xmm3,xmm3,xmm3
vxorps xmm0,xmm0,xmm0
mov    rax,rcx
or     rax,0x10
cmp    rax,rsi
jbe    1003650 <dist.l2_f32.Euclid(16,8).call+0x150>
jmp    100364b <dist.l2_f32.Euclid(16,8).call+0x14b>
vxorps xmm0,xmm0,xmm0
xor    ecx,ecx
vxorps xmm2,xmm2,xmm2
vxorps xmm3,xmm3,xmm3
vxorps xmm4,xmm4,xmm4
vxorps xmm5,xmm5,xmm5
vxorps xmm6,xmm6,xmm6
vxorps xmm1,xmm1,xmm1
vxorps xmm7,xmm7,xmm7
cs nop WORD PTR [rax+rax*1+0x0]
mov    rax,rcx
vmovups zmm8,ZMMWORD PTR [rdi+rcx*4]
vmovups zmm9,ZMMWORD PTR [rdi+rcx*4+0x40]
vmovups zmm10,ZMMWORD PTR [rdi+rcx*4+0x80]
vmovups zmm11,ZMMWORD PTR [rdi+rcx*4+0xc0]
vsubps zmm8,zmm8,ZMMWORD PTR [rdx+rcx*4]
vfmadd231ps zmm0,zmm8,zmm8
vsubps zmm8,zmm9,ZMMWORD PTR [rdx+rcx*4+0x40]
vfmadd231ps zmm4,zmm8,zmm8
vsubps zmm8,zmm10,ZMMWORD PTR [rdx+rcx*4+0x80]
vfmadd231ps zmm5,zmm8,zmm8
vsubps zmm8,zmm11,ZMMWORD PTR [rdx+rcx*4+0xc0]
vfmadd231ps zmm6,zmm8,zmm8
vmovups zmm8,ZMMWORD PTR [rdi+rcx*4+0x100]
vsubps zmm8,zmm8,ZMMWORD PTR [rdx+rcx*4+0x100]
vfmadd231ps zmm1,zmm8,zmm8
vmovups zmm8,ZMMWORD PTR [rdi+rcx*4+0x140]
vsubps zmm8,zmm8,ZMMWORD PTR [rdx+rcx*4+0x140]
vmovups zmm9,ZMMWORD PTR [rdi+rcx*4+0x180]
vfmadd231ps zmm7,zmm8,zmm8
vsubps zmm8,zmm9,ZMMWORD PTR [rdx+rcx*4+0x180]
vfmadd231ps zmm3,zmm8,zmm8
vmovups zmm8,ZMMWORD PTR [rdi+rcx*4+0x1c0]
vsubps zmm8,zmm8,ZMMWORD PTR [rdx+rcx*4+0x1c0]
vfmadd231ps zmm2,zmm8,zmm8
add    rcx,0x80
add    rax,0x100
cmp    rax,rsi
jbe    1003560 <dist.l2_f32.Euclid(16,8).call+0x60>
vaddps zmm4,zmm7,zmm4
vaddps zmm3,zmm5,zmm3
vaddps zmm2,zmm6,zmm2
vaddps zmm2,zmm4,zmm2
mov    rax,rcx
or     rax,0x10
cmp    rax,rsi
jbe    1003650 <dist.l2_f32.Euclid(16,8).call+0x150>
mov    rax,rcx
jmp    1003674 <dist.l2_f32.Euclid(16,8).call+0x174>
vmovups zmm4,ZMMWORD PTR [rdi+rcx*4]
vsubps zmm4,zmm4,ZMMWORD PTR [rdx+rcx*4]
vfmadd231ps zmm0,zmm4,zmm4
lea    rax,[rcx+0x10]
add    rcx,0x20
cmp    rcx,rsi
mov    rcx,rax
jbe    1003650 <dist.l2_f32.Euclid(16,8).call+0x150>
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
sub    rcx,rsi
jae    1003793 <dist.l2_f32.Euclid(16,8).call+0x293>
mov    r8d,esi
sub    r8d,eax
and    r8d,0x7
je     10036e7 <dist.l2_f32.Euclid(16,8).call+0x1e7>
cs nop WORD PTR [rax+rax*1+0x0]
vmovss xmm1,DWORD PTR [rdi+rax*4]
vsubss xmm1,xmm1,DWORD PTR [rdx+rax*4]
vfmadd231ss xmm0,xmm1,xmm1
inc    rax
dec    r8
jne    10036d0 <dist.l2_f32.Euclid(16,8).call+0x1d0>
cmp    rcx,0xfffffffffffffff8
ja     1003793 <dist.l2_f32.Euclid(16,8).call+0x293>
data16 data16 data16 data16 data16 cs nop WORD PTR [rax+rax*1+0x0]
vmovss xmm1,DWORD PTR [rdi+rax*4]
vmovss xmm2,DWORD PTR [rdi+rax*4+0x4]
vsubss xmm1,xmm1,DWORD PTR [rdx+rax*4]
vfmadd213ss xmm1,xmm1,xmm0
vsubss xmm0,xmm2,DWORD PTR [rdx+rax*4+0x4]
vfmadd213ss xmm0,xmm0,xmm1
vmovss xmm1,DWORD PTR [rdi+rax*4+0x8]
vsubss xmm1,xmm1,DWORD PTR [rdx+rax*4+0x8]
vmovss xmm2,DWORD PTR [rdi+rax*4+0xc]
vsubss xmm2,xmm2,DWORD PTR [rdx+rax*4+0xc]
vfmadd213ss xmm1,xmm1,xmm0
vfmadd213ss xmm2,xmm2,xmm1
vmovss xmm0,DWORD PTR [rdi+rax*4+0x10]
vsubss xmm0,xmm0,DWORD PTR [rdx+rax*4+0x10]
vfmadd213ss xmm0,xmm0,xmm2
vmovss xmm1,DWORD PTR [rdi+rax*4+0x14]
vsubss xmm1,xmm1,DWORD PTR [rdx+rax*4+0x14]
vfmadd213ss xmm1,xmm1,xmm0
vmovss xmm0,DWORD PTR [rdi+rax*4+0x18]
vsubss xmm2,xmm0,DWORD PTR [rdx+rax*4+0x18]
vmovss xmm0,DWORD PTR [rdi+rax*4+0x1c]
vfmadd213ss xmm2,xmm2,xmm1
vsubss xmm0,xmm0,DWORD PTR [rdx+rax*4+0x1c]
vfmadd213ss xmm0,xmm0,xmm2
add    rax,0x8
cmp    rsi,rax
jne    1003700 <dist.l2_f32.Euclid(16,8).call+0x200>
vxorps xmm0,xmm0,DWORD BCST [rip+0xffffffffffffcc1f]        # 10003bc <__anon_3755+0x24>
pop    rbp
vzeroupper
ret
data16 data16 data16 data16 cs nop WORD PTR [rax+rax*1+0x0]
