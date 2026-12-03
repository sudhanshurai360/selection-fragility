"""Exact-sum checks that never skip (PARITY.md 8.7.5). WRITTEN BY parity/tools/make_inline_tests.py
from parity/fixtures/primitives.json; do not edit by hand. The records keep R CMD check, CRAN and the sdist
(which lack parity/) testing the primitives; the hand-written checks below cover the pass counter, the
certified early exit's schedule and bracket, the branch dispatch, and two run-time tripwires."""
import json
import os

import numpy as np
import pytest

from selection_fragility import _exact

SUM_RECORDS = [
    ('cancellation', ['0x1.5ac7ba0b82f17p-680', '-0x1.25a8eedb1f6e1p-639', '-0x1.f22b295f6eea3p-656', '0x1.28c2b4c4d9c5bp-730', '0x1.7953c1addddffp-652', '0x1.25a8eedb1f6e1p-639', '0x1.d3ffce416a5d8p-730', '-0x1.5ac7ba0b82f17p-680', '0x1.f22b295f6eea3p-656', '-0x1.7953c1addddffp-652'], '0x1.7e6141832211ap-729'),
    ('cancellation', ['0x1.a13534ab8d58cp-646', '-0x1.420bb6dabbf99p-636', '0x1.420bb6dabbf99p-636', '-0x1.a13534ab8d58cp-646'], '0x0.0p+0'),
    ('cancellation', ['-0x1.11fd37f107198p+647', '0x1.6b68ce28dddbep+654', '-0x1.6b68ce28dddbep+654', '0x1.11fd37f107198p+647'], '0x0.0p+0'),
    ('empty', [], '0x0.0p+0'),
    ('exponent_range', ['-0x1.b6fde6d931613p+536', '-0x1.98c585a119c17p-726', '-0x1.3d4b71a2a694dp+610', '0x1.5563a88b4a019p-328', '-0x1.e9838653f9196p+158', '-0x1.d0f0556d2986cp+82', '0x0.17c379dd908f2p-1022', '0x1.d7741a922d134p+410', '0x1.72d9300686f8ep-232', '0x1.335a7d3086e98p+734', '0x1.eab1a046f58fdp-699', '0x1.3c1e6c594c2d4p-577', '0x1.855ef7e1436cbp+511', '-0x1.ace0eb22b4d81p-974', '0x1.9a64b7d05b9ccp+574'], '0x1.335a7d3086e98p+734'),
    ('exponent_range', ['0x1.ae65faf039ff7p+464', '0x1.ec34682bdba7bp-339', '0x1.87aa3d17b0505p+184', '0x1.5cf4184bce93ep-499', '0x1.41d5f4c0eb39ep+548', '0x1.13dbf5a9bc385p-134', '0x1.a3bcf6c2c976cp-934', '0x1.b40e917ddfe0dp+685', '0x1.43d8d902fa9fdp+543', '0x1.60464f39a67c2p+550', '0x1.6e499cc3de5e7p+230', '-0x1.d74795eb93777p-181', '0x1.983c73271769bp+311', '0x1.b886184306ea3p-814', '0x1.ba66b0a795489p+659', '-0x1.cf9e1e4deccf5p+460', '0x1.80d446bf38fcdp+363'], '0x1.b40e91ec798d0p+685'),
    ('exponent_range', ['-0x1.07b2867c7794ep-824', '-0x1.5c5f82bf8ade1p+37', '0x1.6086ef7cde633p-425', '-0x1.a29e670e39a80p-619', '-0x0.0000000000022p-1022', '-0x1.94a75126158b6p+666', '0x1.674dac6efc245p-156', '-0x1.42200c20500b6p+828', '0x1.e501f6ed04ab9p+820', '0x1.6b785d3bf2f3fp-20', '0x1.34d6339948edfp-174', '-0x1.b6ee43b1c4752p-573', '0x1.d96c1af88d1c3p+919', '0x1.b1159d646a2abp-186', '0x1.3190a6388fcd7p-690', '-0x1.2e1491c2f17dbp-555', '0x1.b60117d9297d6p-392', '0x1.47da41f2d80bap+756', '0x1.15e07284bc758p-710', '0x1.7dbb08411f864p+531', '-0x1.08134821154d8p-988'], '0x1.d96c1af88d1c3p+919'),
    ('half_ulp_ties', ['0x1.e2c80765bb17dp-862', '0x1.0000000000000p-915', '0x1.0000000000000p-985'], '0x1.e2c80765bb17ep-862'),
    ('half_ulp_ties', ['0x1.84dfea73e0ca6p-67', '0x1.0000000000000p-120', '-0x1.0000000000000p-190'], '0x1.84dfea73e0ca6p-67'),
    ('half_ulp_ties', ['0x1.1a72bc401ff27p-218', '0x1.0000000000000p-271', '0x1.0000000000000p-341'], '0x1.1a72bc401ff28p-218'),
    ('subnormal', ['-0x0.5f1225e152f48p-1022', '0x0.41e798003ddedp-1022', '-0x0.a255b513f1c3dp-1022', '-0x0.8a90bdcb256c6p-1022', '-0x0.d66ad70f15cc7p-1022', '0x0.2b91ff38a1e7ap-1022'], '-0x1.f4e9d896a02abp-1022'),
    ('subnormal', ['0x1.385908c7d5a5ep-1000', '0x1.e1ea33c6746eep-1002', '-0x1.8ca2272d4d607p-1002', '-0x1.230f103eeaaa4p-999', '0x1.7048ab7e1d7a2p-1000', '0x0.4c91f7d3f8d79p-1022', '-0x0.bee8b6675be8ep-1022', '0x0.60ac0b7e43ac6p-1022', '-0x0.fd3dcf1df9a63p-1022', '0x0.b960dc71d3614p-1022', '0x0.b2849e1260d96p-1022'], '0x1.df5661896dc18p-1002'),
    ('subnormal', ['0x0.33ed59610abd6p-1022'], '0x0.33ed59610abd6p-1022'),
    ('signed_zero', ['-0x0.0p+0'], '0x0.0p+0'),
    ('signed_zero', ['-0x0.0p+0', '-0x0.0p+0'], '0x0.0p+0'),
    ('signed_zero', ['-0x0.0p+0', '-0x0.0p+0', '-0x0.0p+0'], '0x0.0p+0'),
    ('lengths', ['-0x1.05ff8a75c1b29p+13'], '-0x1.05ff8a75c1b29p+13'),
    ('lengths', ['0x1.0f716083037d1p-16', '-0x1.0cbc0d55a7e04p+34'], '-0x1.0cbc0d55a7e00p+34'),
    ('lengths', ['0x1.15610e297ed27p-32', '-0x1.fc057ce57de66p-7', '0x1.48960b24fbe7ep+37'], '0x1.48960b24fbc82p+37'),
    ('rescale_trigger', ['0x1.9b243d8b755e4p+1018'], '0x1.9b243d8b755e4p+1018'),
    ('rescale_trigger', ['0x1.352f3f79a42c9p+1018', '0x1.5507ecab3267dp+1017'], '0x1.dfb335cf3d608p+1018'),
    ('rescale_trigger', ['0x1.73cae7f90bd75p+1017', '0x1.d2ae91a215112p+1016', '-0x1.8efd23d959330p+1016'], '0x1.95a39edd69c66p+1017'),
    ('non_finite', ['nan'], 'nan'),
    ('non_finite', ['0x1.0000000000000p+0', 'nan', 'inf'], 'nan'),
    ('non_finite', ['inf', '-inf'], 'nan'),
    ('rescale_trigger_boundary', ['0x1.0000000000000p+1019', '-0x1.0000000000000p+1019', '0x0.0000000000001p-1022'], '0x0.0000000000001p-1022'),
    ('rescale_trigger_boundary', ['0x1.0000000000000p+1020', '-0x1.0000000000000p+1020', '0x0.0000000000001p-1022'], '0x0.0p+0'),
    ('rescale_trigger_boundary', ['0x1.0000000000000p+1019', '-0x1.0000000000000p+1019', '0x0.0000000000001p-1022', '0x0.0p+0', '0x0.0p+0', '0x0.0p+0'], '0x0.0000000000001p-1022'),
    ('rescale_trigger', ['0x1.c39242a218379p+1019', '-0x1.c39242a218379p+1019', '0x1.f44dd4e8c1c07p-965'], '0x1.f44dd4e8c1c00p-965'),
    ('rescale_trigger', ['0x1.10065d606eb04p+1018', '-0x1.10065d606eb04p+1018', '0x1.e7f043e6e97f8p-991'], '0x1.e7f043e6e97f8p-991'),
    ('half_ulp_ties', ['0x1.237e003448378p+767', '0x1.0000000000000p+714', '0x1.0000000000000p+644'], '0x1.237e003448379p+767'),
    ('cert_exit_midpoint', ['0x1.0000000000001p+60', '0x1.0000000000000p+7', '-0x1.8000000000000p-35', '0x1.0000000000000p-40', '0x1.0000000000000p-40', '0x1.0000000000000p-40', '0x1.0000000000000p-40', '0x1.0000000000000p-40', '0x1.0000000000000p-40', '0x1.0000000000000p-40', '0x1.0000000000000p-40', '0x1.0000000000000p-40', '0x1.0000000000000p-40', '0x1.0000000000000p-40', '0x1.0000000000000p-40', '0x1.0000000000000p-40', '0x1.0000000000000p-40', '0x1.0000000000000p-40', '0x1.0000000000000p-40', '0x1.0000000000000p-40', '0x1.0000000000000p-40', '0x1.0000000000000p-40', '0x1.0000000000000p-40', '0x1.0000000000000p-40', '0x1.0000000000000p-40', '0x1.0000000000000p-40', '0x1.0000000000000p-40', '0x1.0000000000000p-40', '0x1.0000000000000p-40', '0x1.0000000000000p-40', '0x1.0000000000000p-40', '0x1.0000000000000p-40', '0x1.0000000000000p-40', '0x1.0000000000000p-40', '0x1.0000000000000p-40', '0x1.0000000000000p-40', '0x1.0000000000000p-40', '0x1.0000000000000p-40', '0x1.0000000000000p-40', '0x1.0000000000000p-40', '0x1.0000000000000p-40', '0x1.0000000000000p-40', '0x1.0000000000000p-40', '0x1.0000000000000p-40', '0x1.0000000000000p-40', '0x1.0000000000000p-40', '0x1.0000000000000p-40', '0x1.0000000000000p-40', '0x1.0000000000000p-40', '0x1.0000000000000p-40', '0x1.0000000000000p-40', '0x1.0000000000000p-40', '0x1.0000000000000p-40', '0x1.0000000000000p-40', '0x1.0000000000000p-40', '0x1.0000000000000p-40', '0x1.0000000000000p-40', '0x1.0000000000000p-40', '0x1.0000000000000p-40', '0x1.0000000000000p-40', '0x1.0000000000000p-40', '0x1.0000000000000p-40'], '0x1.0000000000002p+60'),
    ('same_sign_near_max', ['-0x1.0000000000000p+92', '-0x1.ffffea025e9f7p+91', '-0x1.ffffe4819c2fbp+91', '-0x1.fffff99f0e9ccp+91', '-0x1.fffffa4c4a1d2p+91', '-0x1.fffff0ad68e5ap+91', '-0x1.fffff74f267cfp+91', '-0x1.fffff470a7e51p+91', '-0x1.fffff741b48a0p+91', '-0x1.fffff5b72b8c6p+91', '-0x1.fffffdccc1489p+91', '-0x1.fffff9c98dcdbp+91', '-0x1.ffffef32a5109p+91', '-0x1.ffffea8109bbap+91', '-0x1.ffffec87de2f8p+91', '-0x1.ffffe90416467p+91', '-0x1.ffffe576d193cp+91', '-0x1.ffffe30140742p+91', '-0x1.ffffe99436f5dp+91', '-0x1.ffffec0b7c396p+91', '-0x1.ffffebad84285p+91', '-0x1.fffff8e254496p+91', '-0x1.fffff73b09a84p+91', '-0x1.fffff4ecc2121p+91', '-0x1.ffffe386e630dp+91', '-0x1.fffff554daed2p+91', '-0x1.ffffe2c758a46p+91', '-0x1.ffffe0c9960afp+91', '-0x1.fffffc33b8539p+91', '-0x1.ffffe27117447p+91', '-0x1.fffff6f83b54fp+91', '-0x1.fffff5d47870ap+91', '-0x1.fffff23ffc95ap+91', '-0x1.fffff6c643779p+91', '-0x1.ffffe106fc55cp+91', '-0x1.fffffc2d76a62p+91', '-0x1.ffffee5b88e0ap+91', '-0x1.fffff1c705f54p+91', '-0x1.fffff35d977adp+91', '-0x1.fffff98ff9008p+91', '-0x1.fffffad5b8ba3p+91', '-0x1.fffffe1a8e6dfp+91', '-0x1.fffff8da6f0afp+91', '-0x1.ffffec25edf22p+91', '-0x1.fffff2f7569e9p+91', '-0x1.ffffe6b4510b5p+91', '-0x1.fffff1e3cac5fp+91', '-0x1.ffffe62b31f4fp+91', '-0x1.fffff31c20e92p+91', '-0x1.fffffb5644f77p+91', '-0x1.fffffffb135a9p+91', '-0x1.fffff8b004193p+91', '-0x1.ffffe4a695941p+91', '-0x1.ffffe84760e67p+91', '-0x1.ffffec630dca1p+91', '-0x1.fffff7ef3dfb9p+91', '-0x1.fffff1a5ce32cp+91', '-0x1.fffff17c8aa65p+91', '-0x1.fffffbfc5f83ap+91', '-0x1.fffff3211e9e7p+91', '-0x1.ffffe2e879fcep+91', '-0x1.ffffefd9576e6p+91', '-0x1.ffffe604da318p+91', '-0x1.fffff0a85e3fdp+91', '-0x1.ffffef6612a67p+91', '-0x1.fffffb1244969p+91', '-0x1.ffffe6e2a331cp+91', '-0x1.ffffe25f4dca2p+91', '-0x1.ffffeddddadbep+91', '-0x1.ffffe52de2c85p+91', '-0x1.fffff4cb29ba2p+91', '-0x1.ffffe0c163f39p+91', '-0x1.ffffeb4daa908p+91', '-0x1.fffffaf239cd3p+91', '-0x1.ffffeade01f44p+91', '-0x1.fffff9fbc903bp+91', '-0x1.fffffd476241ap+91', '-0x1.ffffec676af96p+91', '-0x1.fffff2a53d50cp+91', '-0x1.fffff2cb65f88p+91', '-0x1.ffffeeda28710p+91', '-0x1.ffffe2056d243p+91', '-0x1.ffffec30ef30dp+91', '-0x1.ffffec89f5d01p+91', '-0x1.fffff94322944p+91', '-0x1.ffffeee82c4b9p+91', '-0x1.fffff04723059p+91', '-0x1.ffffe7d45d28dp+91', '-0x1.ffffeb5339f0bp+91', '-0x1.ffffe3b896a7ep+91', '-0x1.ffffea087041bp+91', '-0x1.fffff7ed5cb7ap+91', '-0x1.fffffd12efbb3p+91', '-0x1.ffffe78718ee8p+91', '-0x1.ffffe0c7e721bp+91', '-0x1.ffffef2cdf139p+91', '-0x1.ffffe46d5e53ap+91', '-0x1.ffffed178b426p+91', '-0x1.ffffe2298f8ccp+91', '-0x1.fffff6e4d5990p+91', '-0x1.fffff977ace0fp+91', '-0x1.ffffe7bc1c7e0p+91', '-0x1.fffffbcf9901fp+91', '-0x1.ffffed46e3cf2p+91', '-0x1.fffff49bcadf7p+91', '-0x1.fffff4409e54cp+91', '-0x1.fffff14e3a980p+91', '-0x1.ffffe5b0e4043p+91', '-0x1.ffffe41f46d1bp+91', '-0x1.ffffe88e6b121p+91', '-0x1.ffffe5382af73p+91', '-0x1.fffffb8c8d0ffp+91', '-0x1.ffffe21258d57p+91', '-0x1.ffffe3235eac3p+91', '-0x1.fffffff7e9b40p+91', '-0x1.fffff98b8478ap+91', '-0x1.ffffe5b07a78fp+91', '-0x1.ffffeb153672ep+91', '-0x1.ffffed65b4011p+91', '-0x1.fffffcc30b370p+91', '-0x1.ffffe131b977dp+91', '-0x1.ffffe738272d6p+91', '-0x1.ffffea01bef8ep+91', '-0x1.fffff310df8cdp+91', '-0x1.ffffe2f0b7987p+91', '-0x1.ffffe073359dep+91', '-0x1.fffff56509ddcp+91', '-0x1.fffffc97d9272p+91', '-0x1.fffffbc56d881p+91', '-0x1.ffffe20f6934ap+91', '-0x1.fffffbaf50f00p+91', '-0x1.fffffb2a8a377p+91', '-0x1.ffffe53f59abfp+91', '-0x1.ffffef4e0d981p+91', '-0x1.ffffe4e14f68dp+91', '-0x1.fffffa705fa6cp+91', '-0x1.ffffe4802ba07p+91', '-0x1.fffff24635e4fp+91', '-0x1.fffff1ecd3074p+91', '-0x1.fffff1d3e7fe9p+91', '-0x1.ffffeb2f4ee09p+91', '-0x1.ffffeca61f2cdp+91', '-0x1.ffffe978944b5p+91', '-0x1.ffffe1b1a9027p+91', '-0x1.ffffefa5d550bp+91', '-0x1.ffffeee7390fbp+91', '-0x1.ffffeb4f957d4p+91', '-0x1.ffffe8b208f30p+91', '-0x1.fffff0f332c7bp+91', '-0x1.fffff863edef0p+91', '-0x1.fffff67fe6e9bp+91', '-0x1.ffffe205368f1p+91', '-0x1.ffffe01d9f3bdp+91', '-0x1.ffffeb82b74a1p+91', '-0x1.ffffe2c690062p+91', '-0x1.fffff5663a0a5p+91', '-0x1.ffffea24c328dp+91', '-0x1.ffffede8bc0d1p+91', '-0x1.ffffe3b62397ap+91', '-0x1.ffffea5479829p+91', '-0x1.ffffe289f2a72p+91', '-0x1.ffffebcdab8c3p+91', '-0x1.ffffe4366f8d2p+91', '-0x1.ffffe58556976p+91', '-0x1.fffff8b5fec22p+91', '-0x1.ffffe32b129e7p+91', '-0x1.fffff8557f2fbp+91', '-0x1.fffff4b066084p+91', '-0x1.fffff571a713cp+91', '-0x1.ffffe82bcc532p+91', '-0x1.fffff0f94d2b5p+91', '-0x1.ffffedb6ab4d8p+91', '-0x1.fffff69007cf1p+91', '-0x1.ffffe9d7932abp+91', '-0x1.fffff93a1072fp+91', '-0x1.fffff865a4a8fp+91', '-0x1.fffff9068abb4p+91', '-0x1.ffffedeb19964p+91', '-0x1.ffffe1f5688a4p+91', '-0x1.ffffe76a93be9p+91', '-0x1.ffffe691adaebp+91', '-0x1.ffffea51e4d10p+91', '-0x1.ffffeb1b60615p+91', '-0x1.fffff5004d0d5p+91', '-0x1.fffff02edbe75p+91', '-0x1.fffffbf552f4ep+91', '-0x1.ffffeac61640fp+91', '-0x1.fffffa89d9b43p+91', '-0x1.ffffebb0ac444p+91', '-0x1.ffffefac8e105p+91', '-0x1.ffffe59be92c0p+91', '-0x1.ffffe6e714611p+91'], '-0x1.7ffff32b6290ap+99'),
]
PASS_RECORDS = [  # (family, x, expected sum, passes on the extract branch)
    ('cert_exit_midpoint', ['-0x1.495c922b73749p-63', '-0x1.0fd5b1a80747cp-140', '-0x1.6737151e880e0p-97', '0x1.cce0225f8602ep-127', '0x1.914809d66c509p-22', '0x1.3b60e7524f900p-46', '-0x1.c90eeab21a135p-73', '0x1.761a6ede86bbfp-96', '-0x1.cf70247ff19bfp-163', '0x1.8261a4ae029b6p-41', '-0x1.0f1508653f2b9p-122', '-0x1.86b0a60c48634p-113', '0x1.022357d3a5f93p-69', '0x1.782eee1b1b57bp-132', '0x1.ce27af0a36204p-145', '0x1.19892eb049bd2p-103', '0x1.0d954f2350169p-86', '0x1.dc006762356b3p-72', '-0x1.3d21cfe50e3a3p-82', '-0x1.bbc343d5675eep-146', '0x1.3fc7dbf0f2c88p-136', '-0x1.84879df2de8dap-77', '0x1.27a73a298a882p-156', '0x1.e14f3f966583dp-144', '-0x1.dd52b41dcdfcep-90', '0x1.4d08cd3040ef2p-135', '-0x1.56100f9a41107p-44', '-0x1.dea5f1485ea31p-108', '0x1.f27c80e8a351dp-107', '0x1.2dfd3618b6eddp-29', '-0x1.5ad65e49bb693p-134', '-0x1.6a371b0d5bc2dp-151', '0x1.1b19eb5b67623p-139', '-0x1.2604b8f9a880bp-120', '0x1.48732353a85a2p-45', '0x1.87c65104aad9cp-131', '0x1.653a9ab57be8ap-61', '-0x1.75114a2c4f557p-78', '0x1.86b0a60c48634p-113', '0x1.dea5f1485ea31p-108', '0x1.84879df2de8dap-77', '-0x1.a43c9391bc840p-57', '-0x1.ce27af0a36204p-145', '0x1.3e03339340642p-100', '0x1.5bccde9cf4a7fp-152', '0x1.ba88c03ab033dp-128', '0x1.6b388942e546cp-169', '0x1.016c63ab90d8fp-51', '0x1.b6de6c689ff24p-74', '0x1.a7bf112d11724p-111', '0x1.2ed3d6a1f9755p-47', '0x1.e2a552110a5dbp-162', '-0x1.551da04951fc9p-26', '0x1.ab490fcf08cabp-165', '-0x1.87c65104aad9cp-131', '0x1.7408e1654721dp-60', '-0x1.0392c695318a7p-105', '0x1.59e08cab4dfd7p-116', '-0x1.eb9fc325d239fp-17', '-0x1.253456bd02f4ep-102', '0x1.1a5145eb6122ep-121', '0x1.d95e9c8ec5d5ep-36', '0x1.7a46634bec295p-168', '-0x1.33e82c024c7d6p-155', '0x1.4ee2d75d9a357p-171', '0x1.c7cafac63f059p-55', '-0x1.4a46a6ea88b68p-81', '0x1.2604b8f9a880bp-120', '0x1.6936634b99acfp-133', '0x1.a1e9b889e284ap-21', '0x1.b4713189eb221p-38', '0x1.95c1942eb5448p-94', '-0x1.5bccde9cf4a7fp-152', '0x1.83743fbb45913p-59', '-0x1.4c1cc3f688cefp-117', '-0x1.40ab2184755f0p-154', '-0x1.aa1a39d45d8e9p-147', '-0x1.27a73a298a882p-156', '-0x1.4b316206d0f45p-99', '-0x1.f11b345814762p-89', '-0x1.a7bf112d11724p-111', '0x1.3d21cfe50e3a3p-82', '-0x1.f6a64bf48403ap-161', '0x1.044b41e7bc8b6p-123', '0x1.4df57e2ade424p-153', '-0x1.58eb6945d9f91p-98', '0x1.32345265b1d35p-119', '-0x1.e14f3f966583dp-144', '-0x1.94a2006eaf5c0p-76', '-0x1.6340f00ff302fp-25', '0x1.b33bde2bbb7a7p-20', '0x1.88dcc154871e5p-149', '0x1.0392c695318a7p-105', '-0x1.c687f07109632p-37', '-0x1.3ee537714455ep-118', '-0x1.daaf0a6b2d10bp-54', '0x1.dffa1f8cc856fp-126', '0x1.71fa4184640d4p-24', '0x1.89f3f7881df53p-167', '-0x1.814fcc40c32dcp-23', '-0x1.bcfea6f779b96p-164', '-0x1.3c410bf525cf0p-64', '0x1.bbc343d5675eep-146', '0x1.58eb6945d9f91p-98', '-0x1.17faa94607da8p-67', '-0x1.7a46634bec295p-168', '0x1.18c1a545576c5p-85', '0x1.814fcc40c32dcp-23', '-0x1.ba88c03ab033dp-128', '0x1.99251c02940bdp-148', '0x1.253456bd02f4ep-102', '0x1.33e82c024c7d6p-155', '0x1.478a59ed92247p-27', '0x1.6340f00ff302fp-25', '0x1.eb9fc325d239fp-17', '-0x1.9803216731df4p-130', '-0x1.dc006762356b3p-72', '-0x1.016c63ab90d8fp-51', '0x1.4a46a6ea88b68p-81', '0x1.dd52b41dcdfcep-90', '0x1.9803216731df4p-130', '0x1.cb997ddae3a60p-109', '0x1.efbae22d8ac65p-71', '-0x1.22c6a48988ebdp-48', '-0x1.a5673e4f21701p-75', '-0x1.ee5b89b78e5a5p-53', '0x1.57f6f39de4b2ep-80', '0x1.17343a4e1feddp-49', '0x1.772450017ba80p-114', '-0x1.efbae22d8ac65p-71', '-0x1.730134043e764p-42', '0x1.b94f1b88e785dp-110', '0x1.730134043e764p-42', '0x1.495c922b73749p-63', '-0x1.18c1a545576c5p-85', '0x1.c90eeab21a135p-73', '0x1.643d6baa16732p-43', '-0x1.5cc40e212425cp-170', '0x1.a43c9391bc840p-57', '-0x1.26d5af50151c2p-138', '-0x1.b33bde2bbb7a7p-20', '-0x1.b94f1b88e785dp-110', '-0x1.57f6f39de4b2ep-80', '0x1.ca53c0d7c65bcp-91', '-0x1.4df57e2ade424p-153', '-0x1.2fab0fb4f0fefp-65', '0x1.551da04951fc9p-26', '0x1.b194b1db8d972p+39', '-0x1.32345265b1d35p-119', '0x1.a5673e4f21701p-75', '-0x1.93833880332bbp-58', '-0x1.2ed3d6a1f9755p-47', '0x1.859bbfdf825ddp-95', '-0x1.782eee1b1b57bp-132', '-0x1.330df1de9ba98p-137', '-0x1.23954ced7ad4ep-66', '-0x1.793a49b1b2383p-150', '-0x1.ecfd2a4525119p-35', '0x1.5cc40e212425cp-170', '0x1.3082e1be069ccp-83', '-0x1.e2a552110a5dbp-162', '-0x1.6b388942e546cp-169', '-0x1.8261a4ae029b6p-41', '-0x1.4ee2d75d9a357p-171', '-0x1.1096e3d7fdcebp-158', '-0x1.0c17b50d0b007p-50', '0x1.cf70247ff19bfp-163', '0x1.3c410bf525cf0p-64', '-0x1.ab490fcf08cabp-165', '0x1.3ee537714455ep-118', '0x1.0b59b2c1d7e31p-32', '0x1.330df1de9ba98p-137', '-0x1.59e08cab4dfd7p-116', '0x1.0000000000000p-1013', '0x1.050440574661dp-141', '-0x1.d95e9c8ec5d5ep-36', '-0x1.05bdc240fe140p-159', '0x1.b5a760bf77d3ep-56', '-0x1.315b4d29f06dap-101', '0x1.ecfd2a4525119p-35', '0x1.1096e3d7fdcebp-158', '-0x1.b4713189eb221p-38', '-0x1.3a81618ba4292p-28', '-0x1.0e54e7ae99c0fp-104', '0x1.a8ec3a7bbfffdp-129', '-0x1.f5420c04272aap-143', '-0x1.0b59b2c1d7e31p-32', '-0x1.c7cafac63f059p-55', '-0x1.21f88e9d3effbp-30', '0x1.793a49b1b2383p-150', '0x1.6836617c4f2c3p-115', '0x1.b816552210eafp-92', '0x1.6737151e880e0p-97', '-0x1.1a5145eb6122ep-121', '-0x1.cce0225f8602ep-127', '0x1.0cd63e62dfd26p-68', '-0x1.050440574661dp-141', '0x1.c545cb0fc1020p-19', '-0x1.0d954f2350169p-86', '-0x1.00b5f12e51111p-33', '0x1.418f089e46df5p-172', '0x1.26d5af50151c2p-138', '-0x1.a8ec3a7bbfffdp-129', '0x1.96e1f4512010bp-112', '0x1.0fd5b1a80747cp-140', '-0x1.761a6ede86bbfp-96', '0x1.17faa94607da8p-67', '-0x1.772450017ba80p-114', '0x1.00b5f12e51111p-33', '-0x1.57032b384b055p-62', '-0x1.a692bd509f0a2p-93', '-0x1.71fa4184640d4p-24', '0x1.0c17b50d0b007p-50', '0x1.9a47e4b55777fp-166', '0x1.3a81618ba4292p-28', '-0x1.dffa1f8cc856fp-126', '0x1.2fab0fb4f0fefp-65', '-0x1.6936634b99acfp-133', '-0x1.9a47e4b55777fp-166', '-0x1.0000000000000p-14', '0x1.ee5b89b78e5a5p-53', '-0x1.f3dec8912d622p-125', '-0x1.95c1942eb5448p-94', '0x1.05bdc240fe140p-159', '-0x1.89f3f7881df53p-167', '0x1.92653bd2cc326p-40', '0x1.56100f9a41107p-44', '-0x1.f27c80e8a351dp-107', '-0x1.66387db1ab852p-79', '-0x1.478a59ed92247p-27', '0x1.75114a2c4f557p-78', '-0x1.3fc7dbf0f2c88p-136', '0x1.daaf0a6b2d10bp-54', '-0x1.7408e1654721dp-60', '0x1.315b4d29f06dap-101', '-0x1.48732353a85a2p-45', '-0x1.653a9ab57be8ap-61', '-0x1.ca53c0d7c65bcp-91', '-0x1.b6de6c689ff24p-74', '-0x1.246488312d51bp-84', '-0x1.17343a4e1feddp-49', '0x1.bcfea6f779b96p-164', '-0x1.88dcc154871e5p-149', '-0x1.99251c02940bdp-148', '0x1.0e54e7ae99c0fp-104', '0x1.aa1a39d45d8e9p-147', '-0x1.3e03339340642p-100', '0x1.f6a64bf48403ap-161', '-0x1.a1e9b889e284ap-21', '0x1.166e57f9ab964p-31', '-0x1.0000000000000p-15', '0x1.d80f1d2389140p-18', '-0x1.92653bd2cc326p-40', '-0x1.4d08cd3040ef2p-135', '-0x1.643d6baa16732p-43', '0x1.f5420c04272aap-143', '0x1.246488312d51bp-84', '0x1.c687f07109632p-37', '-0x1.1be31f656de1ap-157', '0x1.f11b345814762p-89', '-0x1.b5a760bf77d3ep-56', '0x1.4c1cc3f688cefp-117', '0x1.f3dec8912d622p-125', '-0x1.3b60e7524f900p-46', '-0x1.3082e1be069ccp-83', '-0x1.19892eb049bd2p-103', '-0x1.914809d66c509p-22', '0x1.1be31f656de1ap-157', '0x1.66387db1ab852p-79', '-0x1.96e1f4512010bp-112', '0x1.21f88e9d3effbp-30', '0x1.4b316206d0f45p-99', '0x1.a692bd509f0a2p-93', '-0x1.d80f1d2389140p-18', '-0x1.83743fbb45913p-59', '0x1.5ad65e49bb693p-134', '-0x1.166e57f9ab964p-31', '-0x1.6836617c4f2c3p-115', '-0x1.022357d3a5f93p-69', '-0x1.02dace02b863fp-87', '-0x1.b816552210eafp-92', '-0x1.1b19eb5b67623p-139', '0x1.57032b384b055p-62', '0x1.93833880332bbp-58', '0x1.40ab2184755f0p-154', '0x1.02dace02b863fp-87', '0x1.6a371b0d5bc2dp-151', '0x1.a312bc81ff11ap-39', '-0x1.0cd63e62dfd26p-68', '-0x1.044b41e7bc8b6p-123', '0x1.22c6a48988ebdp-48', '0x1.0000000000000p-15', '0x1.23954ced7ad4ep-66', '-0x1.cb997ddae3a60p-109', '0x1.94a2006eaf5c0p-76', '-0x1.a312bc81ff11ap-39', '-0x1.2dfd3618b6eddp-29', '0x1.0f1508653f2b9p-122', '-0x1.c545cb0fc1020p-19', '-0x1.859bbfdf825ddp-95'], '0x1.b194b1db8d972p+39', 7),
    ('rescale_trigger', ['0x1.9b243d8b755e4p+1018'], '0x1.9b243d8b755e4p+1018', 2),
    ('exponent_range', ['0x1.fffffffffffffp+1023'], '0x1.fffffffffffffp+1023', 2),
]
FREXP_RECORDS = [
    ('0x0.0000000000001p-1022', -1073),
    ('0x1.0000000000000p-1022', -1021),
    ('0x1.0000000000000p+0', 1),
    ('0x1.fffffffffffffp+1022', 1023),
    ('0x1.0000000000000p+1023', 1024),
    ('0x1.fffffffffffffp+1023', 1024),
]
POW2_RECORDS = [
    (-1074, '0x0.0000000000001p-1022'),
    (-1073, '0x0.0000000000002p-1022'),
    (-1023, '0x0.8000000000000p-1022'),
    (-1022, '0x1.0000000000000p-1022'),
    (-1, '0x1.0000000000000p-1'),
    (0, '0x1.0000000000000p+0'),
    (1, '0x1.0000000000000p+1'),
    (1022, '0x1.0000000000000p+1022'),
    (1023, '0x1.0000000000000p+1023'),
]
STEP2_RECORDS = [  # (kind, family, x, w, expected)
    ('mean', 'cancellation', ['0x1.5ac7ba0b82f17p-680', '-0x1.25a8eedb1f6e1p-639', '-0x1.f22b295f6eea3p-656', '0x1.28c2b4c4d9c5bp-730', '0x1.7953c1addddffp-652', '0x1.25a8eedb1f6e1p-639', '0x1.d3ffce416a5d8p-730', '-0x1.5ac7ba0b82f17p-680', '0x1.f22b295f6eea3p-656', '-0x1.7953c1addddffp-652'], [], ['0x1.31e7679c1b415p-732']),
    ('var', 'cancellation', ['0x1.5ac7ba0b82f17p-680', '-0x1.25a8eedb1f6e1p-639', '-0x1.f22b295f6eea3p-656', '0x1.28c2b4c4d9c5bp-730', '0x1.7953c1addddffp-652', '0x1.25a8eedb1f6e1p-639', '0x1.d3ffce416a5d8p-730', '-0x1.5ac7ba0b82f17p-680', '0x1.f22b295f6eea3p-656', '-0x1.7953c1addddffp-652'], [], ['0x0.0p+0']),
    ('median', 'cancellation', ['0x1.5ac7ba0b82f17p-680', '-0x1.25a8eedb1f6e1p-639', '-0x1.f22b295f6eea3p-656', '0x1.28c2b4c4d9c5bp-730', '0x1.7953c1addddffp-652', '0x1.25a8eedb1f6e1p-639', '0x1.d3ffce416a5d8p-730', '-0x1.5ac7ba0b82f17p-680', '0x1.f22b295f6eea3p-656', '-0x1.7953c1addddffp-652'], [], ['0x1.7e6141832211ap-730']),
    ('mean', 'exponent_range', ['0x1.0000000000000p+1023', '-0x1.405c213b95751p+1023', '0x1.cf2ce172ebce9p+1023', '0x1.2f389427886bfp+1022', '0x1.ecc7110eaf30fp+1020', '0x1.520ddeea716ffp+1019', '-0x1.58d8f67add7ffp+1021', '-0x1.48fe80749ef6dp+1023', '0x1.fadb8de3f4b8bp+1022', '-0x1.f4fe2cc47d45fp+1021', '0x1.73fa0e1d0a2ebp+1022'], [], ['inf']),
    ('var', 'exponent_range', ['0x1.0000000000000p+1023', '-0x1.405c213b95751p+1023', '0x1.cf2ce172ebce9p+1023', '0x1.2f389427886bfp+1022', '0x1.ecc7110eaf30fp+1020', '0x1.520ddeea716ffp+1019', '-0x1.58d8f67add7ffp+1021', '-0x1.48fe80749ef6dp+1023', '0x1.fadb8de3f4b8bp+1022', '-0x1.f4fe2cc47d45fp+1021', '0x1.73fa0e1d0a2ebp+1022'], [], ['inf']),
    ('median', 'exponent_range', ['0x1.0000000000000p+1023', '-0x1.405c213b95751p+1023', '0x1.cf2ce172ebce9p+1023', '0x1.2f389427886bfp+1022', '0x1.ecc7110eaf30fp+1020', '0x1.520ddeea716ffp+1019', '-0x1.58d8f67add7ffp+1021', '-0x1.48fe80749ef6dp+1023', '0x1.fadb8de3f4b8bp+1022', '-0x1.f4fe2cc47d45fp+1021', '0x1.73fa0e1d0a2ebp+1022'], [], ['0x1.ecc7110eaf30fp+1020']),
    ('mean', 'half_ulp_ties', ['0x1.e2c80765bb17dp-862', '0x1.0000000000000p-915', '0x1.0000000000000p-985'], [], ['0x1.41daaf9927654p-863']),
    ('var', 'half_ulp_ties', ['0x1.e2c80765bb17dp-862', '0x1.0000000000000p-915', '0x1.0000000000000p-985'], [], ['0x0.0p+0']),
    ('median', 'half_ulp_ties', ['0x1.e2c80765bb17dp-862', '0x1.0000000000000p-915', '0x1.0000000000000p-985'], [], ['0x1.0000000000000p-915']),
    ('mean', 'subnormal', ['-0x0.5f1225e152f48p-1022', '0x0.41e798003ddedp-1022', '-0x0.a255b513f1c3dp-1022', '-0x0.8a90bdcb256c6p-1022', '-0x0.d66ad70f15cc7p-1022', '0x0.2b91ff38a1e7ap-1022'], [], ['-0x0.537c4ec3c55c7p-1022']),
    ('var', 'subnormal', ['-0x0.5f1225e152f48p-1022', '0x0.41e798003ddedp-1022', '-0x0.a255b513f1c3dp-1022', '-0x0.8a90bdcb256c6p-1022', '-0x0.d66ad70f15cc7p-1022', '0x0.2b91ff38a1e7ap-1022'], [], ['0x0.0p+0']),
    ('median', 'subnormal', ['-0x0.5f1225e152f48p-1022', '0x0.41e798003ddedp-1022', '-0x0.a255b513f1c3dp-1022', '-0x0.8a90bdcb256c6p-1022', '-0x0.d66ad70f15cc7p-1022', '0x0.2b91ff38a1e7ap-1022'], [], ['-0x0.74d171d63c307p-1022']),
    ('mean', 'signed_zero', ['-0x0.0p+0'], [], ['0x0.0p+0']),
    ('median', 'signed_zero', ['-0x0.0p+0'], [], ['0x0.0p+0']),
    ('var', 'signed_zero', ['-0x0.0p+0', '-0x0.0p+0'], [], ['0x0.0p+0']),
    ('mean', 'lengths', ['-0x1.05ff8a75c1b29p+13'], [], ['-0x1.05ff8a75c1b29p+13']),
    ('median', 'lengths', ['-0x1.05ff8a75c1b29p+13'], [], ['-0x1.05ff8a75c1b29p+13']),
    ('var', 'lengths', ['0x1.0f716083037d1p-16', '-0x1.0cbc0d55a7e04p+34'], [], ['0x1.1a1a460eedfe7p+67']),
    ('mean', 'rescale_trigger', ['0x1.9b243d8b755e4p+1018'], [], ['0x1.9b243d8b755e4p+1018']),
    ('median', 'rescale_trigger', ['0x1.9b243d8b755e4p+1018'], [], ['0x1.9b243d8b755e4p+1018']),
    ('var', 'rescale_trigger', ['0x1.352f3f79a42c9p+1018', '0x1.5507ecab3267dp+1017'], [], ['inf']),
    ('median', 'ties', ['0x1.0000000000000p+1', '0x1.0000000000000p+1', '-0x1.0000000000000p+0', '-0x1.8000000000000p+1', '0x1.8000000000000p+1', '-0x1.0000000000000p+0', '-0x1.0000000000000p+1'], [], ['-0x1.0000000000000p+0']),
    ('var', 'constant_and_tiny', ['0x1.0000000000000p+0', '0x1.0000000000000p+0'], [], ['0x0.0p+0']),
    ('mean', 'constant_and_tiny', ['0x1.0000000000000p+0', '0x1.0000000000000p+0'], [], ['0x1.0000000000000p+0']),
    ('wmean', 'cancellation', ['0x1.5ac7ba0b82f17p-680', '-0x1.25a8eedb1f6e1p-639', '-0x1.f22b295f6eea3p-656', '0x1.28c2b4c4d9c5bp-730', '0x1.7953c1addddffp-652', '0x1.25a8eedb1f6e1p-639', '0x1.d3ffce416a5d8p-730', '-0x1.5ac7ba0b82f17p-680', '0x1.f22b295f6eea3p-656', '-0x1.7953c1addddffp-652'], ['0x1.e47ed93858507p+281', '0x1.ee8c83f30b2cap+5', '0x1.7f95675db5efep-11', '0x1.e6fdda3205d00p-302', '0x1.cdb7ada323915p-13', '0x1.a20754e8fb550p-96', '0x1.090590ce883b2p-479', '0x1.8b918e803802cp+24', '0x1.f5dea0852f838p-92', '0x1.031ed1a4be340p-584'], ['0x1.5ac7ba0b82f17p-680']),
    ('wmean', 'half_ulp_ties', ['0x1.e2c80765bb17dp-862', '0x1.0000000000000p-915', '0x1.0000000000000p-985'], ['0x0.000000000030ap-1022', '0x0.0000000001b88p-1022', '0x0.0000000000073p-1022'], ['0x1.7a6501e5ac240p-865']),
    ('wmean', 'subnormal', ['-0x0.5f1225e152f48p-1022', '0x0.41e798003ddedp-1022', '-0x0.a255b513f1c3dp-1022', '-0x0.8a90bdcb256c6p-1022', '-0x0.d66ad70f15cc7p-1022', '0x0.2b91ff38a1e7ap-1022'], ['0x0.00000000032f8p-1022', '0x0.000000000368bp-1022', '0x0.000000000011bp-1022', '0x0.0000000002a0dp-1022', '0x0.0000000003a80p-1022', '0x0.00000000005cfp-1022'], ['-0x0.5bc864014c27bp-1022']),
    ('wmean', 'signed_zero', ['-0x0.0p+0'], ['0x0.0000000002a05p-1022'], ['0x0.0p+0']),
    ('wmean', 'lengths', ['-0x1.05ff8a75c1b29p+13'], ['0x1.0000000000000p+0'], ['-0x1.05ff8a75c1b29p+13']),
    ('scale_weights', 'scale_weights', [], ['0x0.0000000000001p-1022', '0x0.0p+0', '0x0.0p+0', '0x0.0000000000001p-1022'], ['0x1.0000000000000p+0', '0x0.0p+0', '0x0.0p+0', '0x1.0000000000000p+0']),
]
KSTAR_RECORDS = [  # (family, la, lb, w, k, removed 0-based)
    ('kstar_R_equals_tau', ['0x0.0p+0', '0x1.d99999999999ap+1', '0x1.8000000000000p+0', '0x0.0p+0', '0x0.0p+0', '0x1.ccccccccccccdp+2', '0x1.c000000000000p+1', '0x1.2cccccccccccdp+3', '0x0.0p+0', '0x1.f333333333333p+2', '0x1.f333333333333p+2'], ['0x1.62b90e4b8de00p-35', '0x1.a000000000000p+2', '0x1.0cccccccccccdp+1', '0x1.7de69f9594600p-35', '-0x1.428f5b2d4b85ep-34', '0x1.0cccccccccccdp+3', '0x1.9333333333333p+2', '0x1.4000000000000p+3', '-0x1.1232c705e0600p-39', '0x1.f333333333333p+2', '0x1.f333333333333p+2'], ['0x1.8000000000000p+0', '0x1.8000000000000p+0', '0x1.0000000000000p+0', '0x1.c000000000000p+0', '0x1.0000000000000p+0', '0x1.0000000000000p+0', '0x1.0000000000000p+0', '0x1.4000000000000p+0', '0x1.8000000000000p+0', '0x1.8000000000000p+0', '0x1.c000000000000p+0'], 5, [1, 6, 5, 7, 2]),
    ('kstar_est_straddle_down', ['0x1.a000000000000p+2', '0x1.999999999999ap-1', '0x1.ccccccccccccdp+2', '0x0.0p+0', '0x1.6000000000000p+2', '0x1.ecccccccccccdp+2', '0x1.2333333333333p+3', '0x1.4cccccccccccdp+0', '0x1.3000000000000p+3', '0x1.6666666666666p+2'], ['0x1.fcccccccccccdp+3', '-0x1.8000000000000p+1', '0x1.4000000000000p+3', '0x1.c79b7b978d382p+1', '0x1.b333333333333p+2', '0x1.299999999999ap+3', '0x1.24cccccccccccp+4', '0x1.3333333333334p+3', '0x1.7333333333333p+2', '0x1.c333333333333p+3'], ['0x1.77a7ec7b88d13p+0', '0x1.9529f02aefb07p+0', '0x1.d3a9c5b1eb8f5p+0', '0x1.0000000000000p+0', '0x1.629f12dda3fe4p+0', '0x1.080f94a77503cp+0', '0x1.a9b0b0d06741bp+0', '0x1.7d54a0446b98dp+0', '0x1.a6da3d6c240a5p+0', '0x1.61bb12d27c556p+0'], 4, [6, 0, 7, 9]),
    ('kstar_ties', ['0x1.0000000000000p+1', '0x1.0000000000000p+0', '0x1.0000000000000p+1', '0x1.0000000000000p+2', '0x1.0000000000000p+1'], ['0x1.8000000000000p+1', '0x1.0000000000000p+1', '0x1.0000000000000p+1', '0x1.8000000000000p+1', '0x1.0000000000000p+0'], ['0x1.0000000000000p+0', '0x1.0000000000000p+0', '0x1.0000000000000p+0', '0x1.0000000000000p-1', '0x1.0000000000000p-1'], 1, [0]),
    ('kstar_early_exit_equal', ['0x1.999999999999ap+1', '0x1.6000000000000p+2', '0x1.8cccccccccccdp+2', '0x1.4cccccccccccdp+2', '0x0.0p+0', '0x1.4000000000000p+1', '0x1.4666666666666p+2', '0x0.0p+0'], ['0x1.6000000000000p+2', '0x1.999999999999ap+1', '0x1.4000000000000p+1', '0x1.4666666666666p+2', '0x1.121bb63194109p-35', '0x1.8cccccccccccdp+2', '0x1.4cccccccccccdp+2', '0x0.0p+0'], ['0x1.4000000000000p+0', '0x1.4000000000000p+0', '0x1.4000000000000p+0', '0x1.0000000000000p+0', '0x1.0000000000000p+0', '0x1.4000000000000p+0', '0x1.0000000000000p+0', '0x1.0000000000000p+0'], 0, []),
    ('kstar_early_exit_above', ['0x0.0p+0', '0x1.7333333333333p+2', '0x1.acccccccccccdp+2', '0x0.0p+0', '0x1.2cccccccccccdp+2', '0x1.e666666666666p+1', '0x1.1333333333333p+3', '0x1.999999999999ap+0'], ['0x0.0p+0', '0x1.acccccccccccdp+2', '0x1.7333333333333p+2', '0x1.12702778ccda6p-35', '0x1.999999999999ap+0', '0x1.1333333333333p+3', '0x1.e666666666666p+1', '0x1.2cccccccccccdp+2'], ['0x1.0000000000000p+0', '0x1.0000000000000p+0', '0x1.0000000000000p+0', '0x1.0000000000000p+0', '0x1.0000000000000p+0', '0x1.0000000000000p+0', '0x1.0000000000000p+0', '0x1.0000000000000p+0'], 1, [5]),
    ('kstar_h2_scale', ['0x1.ccccccccccccdp+0', '0x1.999999999999ap-4', '0x1.0000000000000p+2', '0x1.999999999999ap-3', '0x1.999999999999ap+0', '0x1.8cccccccccccdp+1', '0x1.ccccccccccccdp-1', '0x1.3333333333333p+0', '0x1.6666666666666p+0', '0x1.f333333333333p+1', '0x1.6666666666666p+0', '0x1.0000000000000p+1'], ['0x1.0000000000000p+1', '0x1.0000000000000p+1', '0x1.e666666666666p+0', '0x1.999999999999ap-3', '0x1.199999999999ap+0', '0x1.ccccccccccccdp-1', '0x1.199999999999ap+0', '0x1.e666666666666p+1', '0x1.3333333333333p-2', '0x1.8cccccccccccdp+1', '0x1.ccccccccccccdp+1', '0x1.f333333333333p+1'], ['0x1.4000000000000p+300', '0x1.c000000000000p+300', '0x1.0000000000000p+300', '0x1.8000000000000p+300', '0x1.0000000000000p+300', '0x1.0000000000000p+300', '0x1.4000000000000p+300', '0x1.4000000000000p+300', '0x1.0000000000000p+300', '0x1.0000000000000p+300', '0x1.8000000000000p+300', '0x1.0000000000000p+300'], 2, [1, 10]),
    ('kstar_h2_1e-310', ['0x1.79ca10c924223p-67', '0x1.79ca10c924223p-67', '0x1.79ca10c924223p-67', '0x1.79ca10c924223p-67', '0x1.79ca10c924223p-67', '0x1.79ca10c924223p-67', '0x1.79ca10c924223p-67', '0x1.79ca10c924223p-67', '0x1.79ca10c924223p-67', '0x1.79ca10c924223p-67'], ['0x1.1b578c96db19bp-65', '0x1.1b578c96db19bp-65', '0x1.1b578c96db19bp-65', '0x1.1b578c96db19bp-65', '0x1.1b578c96db19bp-65', '0x1.1b578c96db19bp-65', '0x1.1b578c96db19bp-65', '0x1.1b578c96db19bp-65', '0x1.1b578c96db19bp-65', '0x1.1b578c96db19bp-65'], ['0x0.012688b70e62bp-1022', '0x0.012688b70e62bp-1022', '0x0.012688b70e62bp-1022', '0x0.012688b70e62bp-1022', '0x0.012688b70e62bp-1022', '0x0.012688b70e62bp-1022', '0x0.012688b70e62bp-1022', '0x0.012688b70e62bp-1022', '0x0.012688b70e62bp-1022', '0x0.012688b70e62bp-1022'], 10, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]),
    ('kstar_h2_underflow', ['0x1.599999999999ap+1', '0x1.2d9d5d24c02aap+297', '0x1.2d9d5d24c02aap+299', '0x1.922726dbaae39p+299', '0x1.6666666666666p+1', '0x1.f6b0f092959c7p+297', '0x1.5fe2420035871p+300', '0x1.535108c958300p+300', '0x1.2d9d5d24c02aap+297', '0x1.3333333333333p+1'], ['0x1.a666666666666p+1', '0x1.999999999999ap-1', '0x1.3333333333333p+0', '0x1.3333333333333p-2', '0x1.999999999999ap+0', '0x1.2666666666666p+1', '0x1.ccccccccccccdp-1', '0x1.ccccccccccccdp+0', '0x1.999999999999ap+1', '0x1.c000000000000p+1'], ['0x1.8000000000000p+300', '0x1.dc4f69aaf869ap-770', '0x1.e8186cf73d1d8p-770', '0x1.d76c4ae90ecd6p-770', '0x1.56fdd21c905aep+300', '0x1.d16d7d407dd32p-760', '0x1.058b4c0a89808p-770', '0x1.8944293b48507p-770', '0x1.c1313b83b3f6ap-760', '0x1.606abeacaf993p+300'], 0, []),
    ('kstar_realistic', ['0x1.8000000000000p+1', '0x1.0000000000000p+1', '-0x1.999999999999ap-3', '0x1.0000000000000p-1', '0x1.999999999999ap+2', '0x1.3333333333333p+0', '0x1.0000000000000p-1', '0x1.6000000000000p+2', '0x1.3333333333333p+2'], ['0x1.8cccccccccccdp+1', '0x1.3333333333333p+0', '0x1.0000000000000p+1', '0x1.ccccccccccccdp-1', '0x1.c666666666666p+2', '0x1.0000000000000p+0', '0x1.999999999999ap-3', '0x1.1333333333333p+2', '0x1.4000000000000p+1'], ['0x1.dffb690b94ba5p-1', '0x1.070aa43470103p+0', '0x1.cea1b48ea3329p-1', '0x1.0d28bf9d7cf1fp+0', '0x1.efa2cc3810a8fp-1', '0x1.70c3af2ef7e54p-1', '0x1.ab8a0c46f5bb1p-1', '0x1.04a88aaaf958fp-1', '0x1.0ed7de4d0ea81p-3'], 1, [2]),
]

FIXTURE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "parity", "fixtures", "primitives.json")


def _floats(hexes):
    return np.array([float.fromhex(h) for h in hexes], dtype=float)


@pytest.mark.parametrize("branch", [None, "fsum", "extract"])
def test_inline_sum_records(branch):
    for fam, x, s in SUM_RECORDS + [r[:3] for r in PASS_RECORDS]:
        assert _exact._xsum(_floats(x), _branch=branch).hex() == s, fam


def test_inline_frexp_and_p2_records():
    for m, e in FREXP_RECORDS:
        assert _exact._frexp_e(float.fromhex(m)) == e, m
    for k, p in POW2_RECORDS:
        assert _exact._p2(k).hex() == p, k


@pytest.mark.parametrize("branch", [None, "fsum", "extract"])
def test_rescale_and_largest_values(branch):
    big, dmax = float.fromhex("0x1p1023"), float.fromhex("0x1.fffffffffffffp+1023")
    assert _exact._xsum(np.array([big, 10.0, -big]), _branch=branch) == 10.0
    assert _exact._xsum(np.array([dmax]), _branch=branch) == dmax


@pytest.mark.skipif(not os.path.exists(FIXTURE), reason="parity fixtures not present")
def test_inline_records_appear_in_the_fixture():
    with open(FIXTURE, encoding="utf-8") as fh:
        recs = json.load(fh)["records"]
    have = {("sum", tuple(r["inputs"]["x"]), r["expected"]["s"]) for r in recs if r["kind"] == "sum"}
    have |= {("frexp_e", r["inputs"]["m"], r["expected"]["e"]) for r in recs if r["kind"] == "frexp_e"}
    have |= {("pow2", r["inputs"]["k"], r["expected"]["p"]) for r in recs if r["kind"] == "pow2"}
    for fam, x, s in SUM_RECORDS + [r[:3] for r in PASS_RECORDS]:
        assert ("sum", tuple(x), s) in have, fam
    for m, e in FREXP_RECORDS:
        assert ("frexp_e", m, e) in have, m
    for k, p in POW2_RECORDS:
        assert ("pow2", k, p) in have, k
    step2 = {(r["kind"], r["family"], tuple(r["inputs"].get("x", [])), tuple(r["inputs"].get("w", [])),
              tuple(r["expected"]["u"] if r["kind"] == "scale_weights" else [r["expected"]["v"]]))
             for r in recs if r["kind"] in ("scale_weights", "mean", "var", "median", "wmean")}
    for kind, fam, x, w, exp in STEP2_RECORDS:
        assert (kind, fam, tuple(x), tuple(w), tuple(exp)) in step2, (kind, fam)
    kst = {(r["family"], tuple(r["inputs"]["la"]), tuple(r["inputs"]["lb"]), tuple(r["inputs"]["w"]),
            r["expected"]["k"], tuple(r["expected"]["removed"])) for r in recs if r["kind"] == "kstar"}
    for fam, la, lb, w, k, removed in KSTAR_RECORDS:
        assert (fam, tuple(la), tuple(lb), tuple(w), k, tuple(removed)) in kst, fam


def _g5_m1_times_w():
    T = 60000
    t = np.arange(1, T + 1)
    w = np.empty(T)
    w[-1] = 1.0
    r = float.fromhex("0x1.fae147ae147aep-1")  # 0.99, never a typed decimal
    for i in range(T - 2, -1, -1):  # an explicit loop, never cumprod or **
        w[i] = w[i + 1] * r
    m1 = 1 + 1 / 100 + ((7919 * t + 104729 * 1) % 1009) / 1009 - 0.5
    return m1 * w


def _pads(p):
    out = []
    for i in range(p):
        big = float.fromhex(f"0x1p{900 - 60 * i}")
        out += [big, -big]
    return out


def test_certified_exit_pass_counts():
    _exact._xsum(_g5_m1_times_w())
    assert _exact._XSUM_PASSES == 2
    tiny = float.fromhex("0x1p-100")
    for n in (12, 300, 60000):
        _exact._xsum(np.array([1.0] + [tiny] * (n - 1)), _branch="extract")
        assert _exact._XSUM_PASSES == 1, n
    for p, k in ((2, 3), (3, 4), (4, 6), (7, 8)):  # p = 4 tells "check every pass" from the schedule
        _exact._xsum(np.array(_pads(p) + [1.0] + [tiny] * 297), _branch="extract")
        assert _exact._XSUM_PASSES == k, p
    for fam, x, s, k in PASS_RECORDS:  # expected counts from the reference model
        _exact._xsum(_floats(x), _branch="extract")
        assert _exact._XSUM_PASSES == k, fam


def test_pass_counter_resets_and_branch_dispatch():
    _exact._xsum(np.array([1.0, 2.0]), _branch="extract")
    assert _exact._XSUM_PASSES >= 1
    _exact._xsum(np.array([]))
    assert _exact._XSUM_PASSES == 0
    _exact._xsum(np.array([1.0, 2.0]), _branch="extract")
    _exact._xsum(np.array([1.0, 2.0]))  # n < 256: the math.fsum branch
    assert _exact._XSUM_PASSES == 0
    _exact._xsum(np.ones(255))
    assert _exact._XSUM_PASSES == 0
    _exact._xsum(np.ones(256))
    assert _exact._XSUM_PASSES >= 1


def test_certified_exit_brackets_downward():
    x = np.array([1.0] + [-float.fromhex("0x1p-56")] * 5)
    assert _exact._xsum(x, _branch="extract").hex() == "0x1.fffffffffffffp-1"


def test_argument_not_modified():
    for x in (np.array([1.0, float.fromhex("0x1p-60")] * 200), np.array([float.fromhex("0x1.8p1022"), 3.0])):
        before = x.copy()
        _exact._xsum(x, _branch="extract")
        _exact._xsum(x)
        assert np.array_equal(x, before)


@pytest.mark.parametrize("branch", [None, "fsum", "extract"])
def test_trigger_boundary_and_infinities(branch):
    p1019, tiny = float.fromhex("0x1p1019"), float.fromhex("0x0.0000000000001p-1022")
    # a + ceil_log2(m) is exactly 1022: the plain path, which keeps the 2^-1074 bit; n = 3 and n = 6 (n + 2 = 8,
    # a power of two, where ceil_log2(n + 2) and ceil_log2(n + 3) differ)
    assert _exact._xsum(np.array([p1019, -p1019, tiny]), _branch=branch) == tiny
    assert _exact._xsum(np.array([p1019, -p1019, tiny, 0.0, 0.0, 0.0]), _branch=branch) == tiny
    dmax = float.fromhex("0x1.fffffffffffffp+1023")
    assert _exact._xsum(np.array([dmax, dmax]), _branch=branch) == float("inf")
    assert _exact._xsum(np.array([float("inf"), -1.0]), _branch=branch) == float("inf")
    assert _exact._xsum(np.array([-float("inf")]), _branch=branch) == -float("inf")


def test_mx_at_a_power_of_two_length():
    # n + 2 = 4 is a power of two: Mx = 2, one pass (Mx one too large takes two)
    s = _exact._xsum(np.array([1.0, float.fromhex("0x1p-50")]), _branch="extract")
    assert s == 1.0 + float.fromhex("0x1p-50")
    assert _exact._XSUM_PASSES == 1


def test_p2_refuses_what_r_refuses():
    for bad in (1.5, 1024, -1075, float("nan"), float("inf"), -float("inf"), True, np.True_, "1", None):
        with pytest.raises(_exact.SelectionFragilityInternalError):
            _exact._p2(bad)


def test_helpers_and_sum_refuse_what_r_refuses():
    for bad in (0, -1.0, float("nan"), float("inf"), True, np.True_, "1", [2.0], np.array([2.0]), 10 ** 400):
        for helper in (_exact._frexp_e, _exact._ceil_log2):
            with pytest.raises(_exact.SelectionFragilityInternalError):
                helper(bad)
    for bad in (None, ["1"], np.array(["1"]), np.array([1 + 1j]), np.array([1.0, None], dtype=object)):
        with pytest.raises(_exact.SelectionFragilityInternalError):
            _exact._xsum(bad)
    for bad in ([[1.0, 2.0], [3.0]], bytearray(b"12"), memoryview(b"12"), np.ma.array([1.0, 2.0], mask=[0, 1])):
        with pytest.raises(_exact.SelectionFragilityInternalError):
            _exact._xsum(bad)
    assert _exact._xsum([1, 2]) == 3.0 and _exact._xsum(np.array([True, True])) == 2.0
    assert _exact._xsum(np.array([1, 2], dtype=np.uint8)) == 3.0
    assert _exact._frexp_e(np.float32(4.0)) == 3 and _exact._ceil_log2(np.int64(4)) == 2


@pytest.mark.parametrize("x", [[], [0.0], [float("nan")], [1.0, 2.0], [1.0] * 300])
def test_unknown_branch_is_refused_on_every_path(x):
    with pytest.raises(_exact.SelectionFragilityInternalError):
        _exact._xsum(np.array(x), _branch="bogus")


def test_internal_error_text_and_class():
    assert issubclass(_exact.SelectionFragilityInternalError, RuntimeError)
    with pytest.raises(_exact.SelectionFragilityInternalError) as err:
        _exact._p2(2000)
    assert str(err.value).startswith("selectionfragility internal error:")


@pytest.mark.parametrize("branch", [None, "fsum", "extract"])
def test_pass_counter_is_zero_for_all_zero_and_non_finite_input(branch):
    for x in ([0.0, -0.0, 0.0], [1.0, float("nan")], [float("inf"), 1.0], [float("inf"), -float("inf")],
              [-float("inf")]):
        _exact._xsum(np.array([1.0, 2.0]), _branch="extract")
        _exact._xsum(np.array(x), _branch=branch)
        assert _exact._XSUM_PASSES == 0, x


@pytest.mark.parametrize("branch", [None, "fsum", "extract"])
def test_inline_step2_records(branch):
    for kind, fam, x, w, exp in STEP2_RECORDS:
        if kind == "scale_weights":
            got = [v.hex() for v in _exact._scale_weights(_floats(w))]
        elif kind == "mean":
            got = [_exact._xmean(_floats(x), _branch=branch).hex()]
        elif kind == "var":
            got = [_exact._xvar(_floats(x), _branch=branch).hex()]
        elif kind == "median":
            got = [_exact._xmedian(_floats(x)).hex()]
        else:
            u = _exact._scale_weights(_floats(w))
            got = [_exact._xwmean(_floats(x), u, _exact._xsum(u, _branch=branch), _branch=branch).hex()]
        assert got == exp, (kind, fam)


def test_step2_hand_checks():
    with pytest.raises(ValueError, match="weights are all zero"):
        _exact._scale_weights([0.0, -0.0])
    assert list(_exact._scale_weights([1.0, 1.0, 0.0])) == [1.0, 1.0, 0.0]  # unit weights unchanged
    assert _exact._xvar([3.7] * 5) == 0.0 and _exact._xvar([1e300, -1e300, 1e300]) == float("inf")
    assert _exact._xmedian([-0.0, 0.0]).hex() == "0x0.0p+0" and _exact._xmedian([3.0, 1.0, 2.0]) == 2.0
    for bad in ([float("nan"), 1.0], [float("inf"), 1.0]):
        with pytest.raises(_exact.SelectionFragilityInternalError):
            _exact._scale_weights(bad)
    # Expected values from the independent reference (parity/tools/primitives_reference.py):
    h = float.fromhex
    assert [v.hex() for v in _exact._scale_weights([-4.0, 1.0])] == ["-0x1.0000000000000p+0", "0x1.0000000000000p-2"]
    assert _exact._xwmean([2.0, 2.0], [1.0, 1.0], 4.0) == 1.0  # su is used, not recomputed
    assert _exact._xvar([h("0x1.1c37937e07ffdp+53"), h("0x1.1c37937e08000p+53")]).hex() == "0x1.2000000000000p+4"
    assert _exact._xvar([h(v) for v in ("0x1.7ffffffffffffp+1", "0x1.8p+1", "0x1.7fffffffffffep+1",
                                        "0x1.7ffffffffffffp+1", "0x1.8000000000002p+1",
                                        "0x1.7fffffffffffdp+1")]).hex() == "0x1.7bbbbbbbbbbbcp-101"
    assert _exact._xvar([h("0x1.7ffffffffffffp+1"), h("0x1.7ffffffffffffp+1"),
                         h("0x1.7fffffffffffdp+1")]).hex() == "0x1.5555555555556p-102"
    assert _exact._xmedian([5e-324, 5e-324]) == 5e-324  # (a + b) / 2, not a / 2 + b / 2
    assert _exact._xmedian([h("0x1.9d0b6a9p-2"), h("0x1.52541698p-48")]).hex() == "0x1.9d0b6a9000055p-3"
    with np.errstate(all="raise"):
        assert _exact._xwmean([1e300], [1e300], 1.0) == float("inf")
    with np.errstate(all="raise"):  # a caller's strict numpy settings change nothing, as in R
        assert _exact._scale_weights([1e300, 1e-300])[1] == 0.0 and _exact._xvar([1e-170, 0.0]) == 0.0
        assert _exact._xmedian([5e-324, 0.0]) == float.fromhex("0x0.0000000000001p-1022") / 2
        assert _exact._xwmean([1e-300], [1e-300], 1.0) == 0.0 and _exact._xsum([1e308, 1e308]) == float("inf")


def test_inline_kstar_records_through_both_cores():
    import importlib
    frag = importlib.import_module("selection_fragility.fragility")
    for fam, la, lb, w, k, removed in KSTAR_RECORDS:
        la_, lb_, w_ = _floats(la), _floats(lb), _floats(w)
        assert tuple(frag._breakdown_number_core(la_, lb_, w_)) == (k, removed), fam
        assert frag._decision_breakdown_core({"a": la_, "b": lb_}, w_, "a")[:3] == (k, "b", removed), fam


def test_tripwires_gradual_underflow_and_no_x87_double_rounding():
    tiny = float.fromhex("0x1p-1060")
    assert tiny * 0.5 > 0
    assert (np.array([tiny]) * 0.5)[0] > 0
    one, a, b, c = 1.0, float.fromhex("0x1p-53"), float.fromhex("0x1p-105"), float.fromhex("0x1p-52")
    assert one + (a + b) == one + c
