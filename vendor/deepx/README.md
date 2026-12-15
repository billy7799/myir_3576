# DEEPX DX-M1M driver for the MYIR LR3576

`lr3576-6.1.75-modules.tar.gz` contains `dx_dma.ko` and `dxrt_driver.ko`
built for the MYIR MYD-LR3576 Linux 6.1.75 BSP, kernel build
`#1 SMP Fri Jun 27 22:50:59 CST 2025`. The installer checks the kernel
release, build string, running configuration, archive checksum and module
vermagic before installing these files.

The modules are Copyright (C) 2018– DEEPX Ltd. and licensed under
GPL-2.0-only. Their corresponding source, including the license text, module
Makefiles and build helpers, is in `driver-source.tar.gz`. It comes from
[DEEPX driver commit 815a0383a823e92592a2c0e5016d954ac59f5627](https://github.com/DEEPX-AI/dx_rt_npu_linux_driver/tree/815a0383a823e92592a2c0e5016d954ac59f5627)
(version 2.7.1, build 2.988eb90).

To rebuild, use the MYIR 6.1.75 BSP kernel build tree for the running board
image and the AArch64 GNU 10.3-2021.07 toolchain. Use the board's uncompressed
`/proc/config.gz` as the kernel configuration (SHA-256
`9c4897450075fc18d94725c17216fa2aa3b69221b8306086a8435b3dc755da82`).
Set `KERNEL_BUILD` to the absolute path of the prepared kernel build tree,
including its generated headers and `Module.symvers`. Put the toolchain on
`PATH` and run:

```bash
tar -xzf driver-source.tar.gz
make -C dxrt-npu-linux-driver/modules DEVICE=m1 PCIE=deepx \
  KERNEL_DIR="$KERNEL_BUILD" ARCH=arm64 CROSS_COMPILE=aarch64-none-linux-gnu-
```

The outputs are `modules/pci_deepx/dx_dma.ko` and
`modules/rt/dxrt_driver.ko`. For another kernel, the installer uses the
matching MYIR headers and the official DEEPX DKMS package.
