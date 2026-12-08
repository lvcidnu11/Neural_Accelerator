.section .text.init
.globl _start
_start:
 la sp, _stack
 call main
 li t0, 0x8000f000
 sd a0, 0(t0)
1: j 1b
