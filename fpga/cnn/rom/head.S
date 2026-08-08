  .section .text.init
  .option norvc
  .globl _prog_start
_prog_start:
  csrr t0, mhartid
  bnez t0, .Lpark
  .option push
  .option norelax
  la gp, __global_pointer$
  .option pop
  li sp, 0x80003ff0
  mv a0, t0
  li a1, 0
  call main
.Lpark:
  wfi
  j .Lpark
