# Euler baseline follows the supervisor's 1.0.5 recipe

Date: 2026-11-28

The Euler job uses the supervisor's 1.0.5 recipe (PyPI install, 48 cores of one socket, one job for all kernels) plus
`-p L -d fp32-if-allowed -r 20`. Who: supervisor's recipe; the flags by Emre and Claude from the protocol (confirmation
pending, see STATUS.md).
