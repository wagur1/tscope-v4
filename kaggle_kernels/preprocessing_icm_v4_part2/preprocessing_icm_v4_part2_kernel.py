#!/usr/bin/env python3
"""
Standalone Kaggle CLI GPU Kernel Script for PreprocessingICM (Lu et al., IEEE TCSVT Dec. 2024)
under the exact `tscope-v4` matched-data, matched-codec protocol.

Push via Kaggle CLI:
    kaggle kernels push -p kaggle_kernels/preprocessing_icm_v4

Self-contained bootstrap:
  1. Verifies GPU / ffmpeg / required Python packages (`scipy`, `ultralytics`, `pycocotools`).
  2. Clones `https://github.com/wagur1/tscope-v4.git` for shared base utilities (`HybridX265STE`,
     `FrozenFPNDetectorTeacher`, `RealVCMVideoDataset`, `eval_multidomain_suite`, `eval_reports`).
  3. Materializes the embedded `models/preprocessing_icm.py` and `scripts/run_preprocessing_icm_v4.py`
     files directly into the cloned repository (with SHA-256 verification) so this kernel executes
     100% standalone on Kaggle even before new files are pushed to GitHub.
  4. Auto-discovers mounted Kaggle datasets (`/kaggle/input/<slug>` and `/kaggle/input/datasets/...`),
     auto-downloads DAVIS-2017 & RWTH KITTI-MOTS RLE annotations, trains PreprocessingICM + QAL with
     checkpoint saving/resume + time-budget guard, and evaluates all T-SCOPE v4 benchmarks.
"""
from __future__ import annotations

import base64
import hashlib
import os
import shutil
import subprocess
import sys
import zlib
from pathlib import Path
from typing import Dict, List


REPO_CLONE_URL = "https://github.com/wagur1/tscope-v4.git"
DEFAULT_WORK_REPO = Path("/tmp/tscope-v4")
DEFAULT_OUT_DIR = Path("/kaggle/working/preprocessing_icm_v4")
DEFAULT_CACHE_DIR = Path("/tmp/vcm_preproc_icm_cache")


# Exact zlib+base64 embedded payloads for newly authored files (SHA-256 verified before execution)
EMBEDDED_FILES: Dict[str, Dict[str, str]] = {
    "models/preprocessing_icm.py": {
        "sha256": "3db4bf42c400c6ab00fdc375cf6d8d4c65ec205a7f6244b1cce85041822bc532",
        "zlib_b64": (
            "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"
        ),
    },
    "scripts/run_preprocessing_icm_v4.py": {
        "sha256": "9cbc5da3dfe82a6ea263f1a5403463ca3a7d10c90df45e64742927120768c865",
        "zlib_b64": (
            "eNrtfWt34zaS6Hf/CqxypptMJFlSuzvdmihnHbe749l+je30zI6jQ1ESJTGWSA5J+RGP7rk/4v7C+0tuVeFBgAQluZN93N3NOWlT"
            "JFAoFAqFegH46p8O11l6OA6jwyC6Ycl9voijZweNRuPgNJq28rgFf9j79TIPW6/jlR9G7DKFf8Nozp6w0xt/ufbzMI7YpzAJlmEU"
            "sFmcsk9pkKTxJMgyKHd28v7AebdmQc78ZbvJzk5PT9nlycXnS/Y6mLRZr9M7+iNbJ1meBv6Kjf4KdfI4mr8NDstwRu7BOpoGKcsX"
            "AQvu/EnORnk2iZOgdXM0Yis/nyyCaWvq535T/ZrE02DCAE4eT+Jl++DgX4J79ZPN137qR3kQZP0DxrptdpxOFmEeTPJ1GvTZKTWi"
            "kJuu/WVrDBUmCxYF69RfAiSJI3TcGXXvuiMmSnzDjlpZ7s8D9lPrQ5ADfPhvdPWs12Qvjpqs23vZZL3nL5rsebc3HEHxl2x0MfGB"
            "jHMPyo/Yn9eAWvgrp/Dx1E9y/vjOvw/SrMn+16v20Yv3LIEurDK3zRu4yNNwki/v2QzeBq3xfYseWJZAZY5wq6Aqc6KY5cEqibEz"
            "0PY8WgVR3mTw+iSObt6e/0TPf34Lo7XM/dafP1FDvXbBCM6o1VoBlVmOb0bskI3Gcb4YuX2OUQvoMOXMM/aXQJpgyoti5VV4h6QG"
            "IJ/D7HUaAwt12s86oyYbvf942f0WfvWe469/Obu8PDukf1vw5UJ84E0AXV8ffz67aPU6vEpn5LLbMF+wLPj7OoAmW9Mw+yUOoxwI"
            "sQzzjIVT6GcI5GZ5zEbZJA2TPDskvLwVMjxH2QMu8cft5H7Ulr25ALyXwOlp/GsQsdEbP8uBJ89bJx8+sPMgg6F73mm9+fSB3fRG"
            "QFsf2BBZY50F3n28jG9eZoM3/jILRiyTYxVEMG+ALq7sTgY4/evHdx+hMJHCz65FCwC0qb61smCOP88vW69PL8/pMcjDyEf+gR9v"
            "Tj5ejFgaEPG7nc4f2K9BGreyRZyr7vx4P07DKWAOvH1Ck+Xi8hTwXYbju96L5yP27fM/AHOK3zDPevAb0L310ymM9TSczYIUaemP"
            "gSrAWnf3MM6Ta/zuqvHpiamQ4aRcQ0GHl4RSq3XCgiSeLDKYgO0XrPU9YAzITBQy4uu37Xb3hdtkp++PYYxfvXqloCdB2qJCDMBP"
            "rhMcaM6aSz8PsrydEDnG8OgBMcRPMdgBjkLW/iWLoxFAT4NsDfPlCctD+IMCYoq0etbW5Z3i+QDe2Vj+tCKeJnEEDU7yPhu9/fhp"
            "8IzG8cVR5+7ZyyN8vF/fHPU6CT6enL9hMGAPvW+bDMXFM/h71NsU3L6KIxBgUThho08nP559Yj+8bv1wjjKk22l2Op0WdMJfJTge"
            "fpjCfJssw6Q1XsaTazaO4xwYz0/YKxjIk7NMccIPMFEWKz+9zvpi9o2Y87w7cflkhEnFnGcd+iknK7w54m/4zCRqOD18pWZmMWfh"
            "0ytemmYrVn5FP386Jv49PhHwgL5vzp93OKfzvz9+vDymqSDe/+nJm1HRSLJcZ4ymLXY9Xq5plCYx0uAuzEniz8Il8QSXlzBmb98f"
            "n+DfVXY4gz9vPl24zIf1boTiO05HKFmxLvFUm1ZFmPQr5nmzNQotz2MhSk5Y2SIYD+KM7OBAvkvnUD8L5G9ghHv5jLwmn2GhWsjn"
            "OJNP2QK6sFS/7tUH5Er5vE6XMCvbQZrGaeldinIvy+XbX8MEuh9w/GElWEAZifwnRIA+5PcJUki8P47um+w1CKgmexdm8O/HBHvo"
            "L5vsQkjVJrtcA4VVn6P1KrlnfsaiROELgm1h/GhHERWJRKP0DnubtXHpls2/hud3sQ/rfZOeswBQuFiP4e/BwfnHj5fe67NzNiD0"
            "HRgS6J7nuW0a/pvAcdtAfRBL4s9BOENx68iKLqxqOU4yIG0bCcJnrvzVDqMsSHOn0zRruQccaZz7gC9fA7xpgBpDnHqzJJLov6FP"
            "sAy8Fh8v+Upg1E90DccLJytZ2yFsygpQ0/r2XZxl/MsSyOVVYHqFTGweuLx9sd61UXx50Nccl2UPVhNc/bmIE5iciY8XwVzIvxgG"
            "ZBrfRtQazBeP2NxbgVjx5rkFvr6cZmvQrsxennx8fXriXXw6Pbng3Ti9A/H0N1ioLmCdkuQTXTw/vfA+wT+nl6JwwJEKvKl/E2ZG"
            "X8oFgpzQBUS9GAZN8JRZiHphArGRLIPpTsBQpF9rk8aDSReuEFIeRKATevOVP8lKEO5gvQqR0p5SREV1kPwXsMB9Pn7nwSLhvTv9"
            "ABrz+7fej/zPX2AGnPwI65/3+fT84uwjfAWpefbBO3l3RqXNhq79OWgqXraANcxL11EEiojEEzSfpUdLrAf6S5N5QLwx6sxevM6T"
            "dQ4TKoKh4gBvgIsEvbI2DacnxlO8lWB/EAoemQzcYvgMmlasJvDr0zfHP72DyfTxPeL9l9Oztz9eXlhawR83WFW9km2gpvL55L0O"
            "V9Sn4tSnrL0gtcZDFQY7KCtzbeev8BYUiyZb+Jk3m62SYO6BPIOa6cHBAS1OHqqS3t+ArD+dvwMx01jkeZL1Dw8RnTawGsyRdhC0"
            "g3zxa3uyOJyAvJiHh0jr4JB48bBQSVukagDjtI5edpI2SOPGwYH34eMHD5dFlCzeh+P3pxfQDhcp0CfngTizAepnsPQ6vQbn1AZa"
            "CGP5I77LM/l8Eyzj6X0UyN/AhvNAqyh+P4PfG5BjXwkdBVUDWJzWEVCYjCbk5hFngsy7OdKn7yExPwgYIGXGf3zNSbycJlyDOlAj"
            "fHx5DNPUe3/8V2LPiz4tJlcgT5sgePMhdFZ0ESZd99tGn4G05f99xY6XS7CL2CJYTluAC2GZMYe0kla3C5qOeHzmKhi9DsB4JoF8"
            "xd6EaZbDC1FZdY4LJSxv4i7IGGZTVG0A1hHBkoCO7IBkeRus6zCHqQKlAFgPgUlYPTssVb4eGAoogPYKoH0F/zLQacC0mwRb4JFM"
            "swAkLq2S/egVg7pWeFzGWkCtfRSvIAsl1XYQTZW3AUN8YWy6XYkbx6v3sm4geekSqM2BYkWSp4IfgQ1JZ+F82G63kQ8dnQ+bOkM1"
            "S0zRLA9sszI4TZ26zTJ9cD05OJgGM+atkykuFGCQOPC/RzpBH/Si9vsYTaQmq74B0ebf99kM1t7cRUvpAyDFVRcyd4WCFXvz1J86"
            "0hyB/9Avg40koNCkEy9B1QfEUNFwm9RiWGzTzHFF08Y7DRitmAiMFDZcEDyHMHPb/nTqOdRCm/th/GWy8AfddgcMDF6mgtOY4zSu"
            "4jReo3GpIaReWLAZc2xQz+Yo8BeK3KC5rMKJdws6feAhizik95EC2QSl+B4VGl1IgQI8LBGZdEOhWK6up2Hq8B/Z4DJdw/iAsQEm"
            "ZnxNP3lP81UCHEYVcYhAA5rNwjtqu82fQZg12lCsoSq0OZJ5cJc7iGl7Cop15ggcUXyi92LQA7rQsgWTYdBY57PWSw0GiOklCAZq"
            "SREBpi9wLSyMmmhIQUfIoaWCHNRrMBSXvNdo+eDfz1gTDWqWL3ywbrHCiIUZ89k8iNbo/9McNOfvTtmoDYBHmn3EyAxBYM6IHFNe"
            "OL1jpEXBE0xwP8vwIVzNvQX9e8sIv/g6EOb5L6AP4uynptANRQoYwRzR4niI9iGujPQg10/8gdYd2OmgBkVxxLEUGCJawhKWvQWL"
            "AW0Ebg5kZGA4LgOe1Zkggi60l/FtkMI34F/Lol5wahqA2Rgx8v7wYUrvi680gQl2nASR00gb1dGFN2jsZYNGOI/iNGi4aErNzMmA"
            "84qcsYBP6RPZOMCO+LmN7qfEcSsFRMezalX8D/0YYbQOKh+BIjnCztrkYnNW/h09DJ5bm1gGOAGhisu+Yy/sbVUIZnRTsc8A9QkO"
            "7KozrLam2Esv2LUUnCyzcrGepRhnTr3Us5pSt0apI0spxdwkJLDU82HtyAh6OFZiFfT4fsA61iLI/4oYW0sJSgAHOd0m6zVZt+PW"
            "Fub0+H4LOE6LbSWQHRQtXGtRjkBwNwkSsB0/XpziVGiiVFoH9OxumWrGiy3CkMv0ekF4gsZ0xm4XAcmR/WUgTMrui9Y4zNmnD29B"
            "h8muGbRFtu19u0bmIDKFyPltsgalwgxB0KA2OvAfIgYiBZ979KwRcIKDwtctdsgrHmizFz9rUhELb11bsHxpzRYY4kqpEKRW0SsD"
            "BkYw5YtkOl/GY6fxNcfQver3ng/7Oi6/R8NZ8HfPJI4kjE4ULAVjUtBFVtPREYWK8cM++dG9Iz/I/iTRvOHuwM3CttMwm8Q3QaoM"
            "Y4+iYl4axzm04YMGSM9ZX/nprpCXuS5TqDf0zlzgz4PJOs1CsCTvVTOgb6NxGEwZGN1MGeP+JI2zjP0LuRhgMT/kzobDMAK78fC7"
            "bLmef48L/5QvzOZnCeXwu/g2CtLvZXni9WWMUZkJesvUDAlB58D1kUxBbLglHQ+TeLkkY7y0es8AaUObo+6izbmh78psw1ERSlyf"
            "HJ1XsuTV8EDxR+rfElGJOXUaFxMOvwp3pCztHpTWVHzZJiUxc0ojr9ZV9fYrDEjyKNgTRg54oDNI0i46+kfz/HCek2gxWhFGjHRv"
            "EhmQqsKeMd5X1YZ5TjNam4KEsZiCvL0Kz5ozQ4AouV9rdAw5J2AqNbBnDVdNm0dqHwhonSQBoiAnGglMemnXclQdWHBx6UUOcxrc"
            "sdDg89ZGTjtm9OlKlB9qWNRQIFhuw6DX0THYPnBVDKC8BQONsXrtkvpMnMX9RcRdUmsuMRcJ2F1MtBwvaUztTKT8WTY2Qr2Q1zbF"
            "pyPf8q5wdhHurV0sI8jCUUeymLCsdcZp4F/rBHvWZjLm1et0X7U+n70GksnockY006JAIxS1STi5xhjUCswe9IpmIMiYPwahyuPf"
            "h+hm4eFok8rK27CD0NB8toXSCrs6Usv6JVqr1wWxta7tpLdNsrZ9YPJoWgbt6iQ+ajMtiO+M/vTp9O0ZDnJ2iF5TIvFxgQd/aRKO"
            "+1x2UO0X9PbWU61oto5sEkCJbOp1QbbjR5BNsCnvArJpCd5+fPq8zVQwFWj4dftutRzJKDBZmKPvYBC+PwRp+3X7l2ReomDhqNpB"
            "RYDLvUgWElKrddRDsFTZEM+m/Pt85jUeuwB8xU74VBPkx4IiyQRj8+yv79+hOiHMEcpFEPMDX1dNQa7/ckx3rmWo3pFKzCnAa2V5"
            "sHK3j3ZBbhzxiVSXdg7zizaGAVukJE1rDA5lXTAnaM/bbCRV/hFr069ex6I+aI7MHRwAdT0EWcMEysCo4QNZ/Ys8KXtxhGihB5Qt"
            "NYZzUxk9NuS2mhQS2B5mj0Rhj6WJ03xYRXYXRwC6NpHLlYddS4lwxNgAuGwwYF0T8a/YRR4kbJ0wzNQSxMxiMFOWIOZu0HyH0UvS"
            "IAvSG9DZaXWDNpeYtkf2VZHoJdfRlloMR+6BhTqqC0gbG6JXnWGZVAGYS2X1moSDUNBjEebnb/HRQSvBSVxibRJstqaG7m4UOcwD"
            "3XyjYsJ8C6IMc0d4KIWCjDKYDhOIJjQKfc39INMurkyD7bWolbF4NgsnmNu3LeCIHouImIDsKzDwpFnHTe48SCOM42aAIGZyTZVP"
            "AgTzPMiFdq8QxCnE1yrhlQGbBmXtYLt9elVAG7pteHIEFFfysoIEqCC6hfNdI6gsdFDCcF+nPBDEIxN+oHcPurQ9Zlvx2SYpevdm"
            "jSsRiB4yOSzYg63jASP7INHYYCCq0WSz5TpbaGjif2ZCTxt+ppixFtwETjVQzdNVJFiNWWnpF1lA7b+FyRv028hyTdZIuSf515K/"
            "+NcZWKuUtgYs4xSkKgBLGO11tAyja2cV8sQTg9x85CgxZ/obOaSG6oXiCIJxes/8vM8eZJObGtIKZpLFdPfiKf3BgAVQBd5tG/K/"
            "+CmqGX0dCzmn2Tryb/xwScmRzgNA2rh/lEsW8oj0alDd9nZEcSqYUkRbcsDu/t0EyflfLn+saBUyKybDlQ1ZeAQi0mej+hwiSptV"
            "YkSfN4Qxd/GUZIroS7Eq16caOUbUVYMpnufERIOGxjm8AhdlGg6Hht6jL46qQo32rlYLoQEV5fdUg7ZH5NytcZHEpiHsxOjrfxd0"
            "fss8srHftgllmzbVKSOmuYeJT0LwcB+eAwIn66uEzfYH0FMop6LkMIV/illzzqFhp0DHmYCWc/LujNzCWZP56zxuSSkHIs90f45U"
            "MXTNiUmpOpipGaP7GdEdSZqLrqEQ4m2jGHy6GrpMZDsmrgwlDQmihtJgfz8ygaOmsF9epR5pW+hX5W1gZAVdH46kDDJUnxEJr4N7"
            "eiLKwt+CHdAXMmBGHXJbNtxKNAwVXtytANSDv8pmEAqu00As0XsfoUZm969DPWOWB/dYtSCPtRJStChyBZWGFRENQ3cgvcGZynAy"
            "spw4cYie9IqI3JTfi5zmIqfJrNHraDXgu16DO7mMGnweixr8e6WGzCqqVOPTX6vLS+oAtHwprbpSnkVlVUqvKhOQtHpcLRaVxLqv"
            "1dDzjLRaRTqRqFmUE7U3ylaikSnZXMhKyD61EUHu1a/W1KUoF2imLFbSLdPE2xmG7knDjagxVkDkcaWnD7ypp8WHp8PNU9YoAXcQ"
            "Z59xIKa8PMQgo/IAoIQ06yppWbx3jVBGVjFLJWsXy7UwpmgI1Fv3oBTvyAqnFkXCCkEiV3b6XBByKlXz/UwlQzCIulbbQeta4WWj"
            "Sc21ZQviFS6xYC90DfqsV2toUcrrValPuxU3o1uy/q5+lYYMOyeqClcrZ1KdLc+lXs7jWSA4tYwjemfkG9Wss1RQLLTjdbicGlnf"
            "fKcNKnDAq3yK1K25zUJ89ktrb/OAlg2evrc701jVlQpGsXifxKCuputJnml7CffYpfaEFS57LVm22OWj1m6ZHm10Qmk6RRQSkyp3"
            "lFlgEomDw0bMR8kWLqXQFi9uhamHS+UUlDXSb/07zN1Q5TB50lticsXhIeu52mqNSXscYUcu0E0aAg+XaP5zCpZjHshfBZ/1C7MC"
            "xwjaReYspc2VJpZnrPwFFxUCSEwWJXaxRjWYSnanPZpaAjjNOE0sueOmxEadhhaRAc4dasE1RSfPpg+ng475PlqveKZ9NuiaXyTh"
            "B9WhKIGm0RuoQTS/4jhn4a/BYHFb+pDxCVaS56SF842Fntz96PGMrGpB/r5BcEprhdSVOQMMBCOYZTRxhpktnILFS7MwzLxogpmv"
            "4/guyGpXIeGapKGjhCBzhNUMI0UM9VksaBRRJgbtVcXxRv8MzfGnD1Br87TPHoo2Njy/uGRMWPRER2YK64nBSl0poQkaxT6Mtx/z"
            "bWPA7Uz4KEbUmNEiPr5mvaY1283KnQaHUh5L9fvebKqxapF8/Vhm3cmDJh+avHhjYUVLCUU2kMKU0E+s5SVoNhEH1pjS4fQOzYYo"
            "acvEftyDVkBuMV2k1wIHeZ3fJzR6bjuPlyAiHXv+nuBPvrGOGmkSEtXSfK3SZttNNQVUTrjP/pJPN1Y74W62zTd9SVKTTeg4IsOi"
            "sJiqNbj+1SypY8r+0devgU1zAsOTVrEqZG2+i4qF798wc6pVxYaAkgpayI0DXf8s9Add/nDtcwkWr5fdR6C65OHEy1bxdUkb3HcX"
            "2AW+C6YklU5gLOR2KosUNYToT3R2gEKBEQpsBpjhzm/mtFpWJN06/6YpzxuqGimxNUhuE5+Nxn+Y2NwqB/M4px1Dab6Ws3aAatrL"
            "kprG5zLtaHfdbXJJzMn/XhQ7qqNINeoHLJsF7Hwd4bZpyhF2Gh9iOl+g0O4552UqDvBHdhOk4exeLibcXcfTcLOM1TB3W87g2yCc"
            "L8j5g1tR2tMgSPDBsW99VFYnd3/wSSBA0C4VbYMAf9vm+4b4xhDyGDp1dV2BkrRo+CoMmO2wnpyD8qwU5uJAzdJmuYhodyD+Ft9L"
            "DD2o5fSmlmcbTIty+Et8NGxOs1dNMRlkcnd1HzTf3iqOruBd/JqDFRut7Put1SbZfmn3KE8OTcC85Vu7+7WbvgUg3NSTgq3U37KH"
            "mzax9sVGrkvaQyxwRI+W7cPMX4XLe5into9ZgLyc39u+4Ykk/irpU4I7fwU/PdIcZHn6YRje5v4o3c7WW4APCFWY3GP42GReky2a"
            "7Jai+NDJNsiPhGdthDCzAz/yZks/V59vwuDWGYO2CVWf8aq60Ypz0UF8kZ7Y1uNx1Bw0k/xO7QMsZA+WhSbI4TPxQYdqTNZTvyG1"
            "K0WtpgyaDzhCFeWR92ga3ISToI01MLeCAzPtNfSkW9tN1qpZ/n1MmwC7L4q2Sbl2LZYUBX+hh6ZsjNe5N6U4GDC/Qxg2C2ZqKtZx"
            "Kxkg4tSaDx/1c4GYM8nX3t+h+7MZiQruB6BtBz4gMFsvqydDmRkaOM8wFjoob093tI3qhPZVI/SCaZij/iTxbJLOpnVhoJ5K4+Gl"
            "wSRW3KbaRV0Od5DT18bQzoA6oO1bLhUbcRlAh0MMdHkhQ+v4xZsFPrqYMkefC27JPbBGN9z+gIpumoCWIG1o6JVEqqoGoRen4XzA"
            "2cLyFak/KI+FpRzhMKijcbVGikYZnQ3kjZNEr2h+sdWlfi391XjqS9S0V7YaJFQH9G9z28ARVbOB9sZmMKvhEcW1N3Uqi1jKCNum"
            "GBgu5OAVfxGgKqGLu4EQ3K6U4lNo4RmmuRW7fUDmiFJGcMNywoOjNaRxL8gEHYUDTWrUoVWSPzpi5f0sGpRmUVAu3YAYWCp0DpN2"
            "eEltmFbIhJ25DlLJkpCvE+60L4IY2he32N1UyT6yV9DNN+1j35rFwdkVpJzHT6gCGolOYDKCOrVK7QrTy27BTC9m7F0R+c4G1iLG"
            "C59k3FgbfsMDywFUHLDTLQ7YSlZmaf9Z0UWwgLWDuRqWBIvSrrCpti2MINbkMjQqKmCDoOQp3xUmI8dbkxpUTm41oYBHNSqN/Nb4"
            "hqm8qJgFmd9Z/VrKvmF/Pn7H9jghUR3CVkQrSDHBZDiu9NFPoexQri69xp/Ieyr/wnG5wkLaiXuglIpSaFC8MwrsvXueaEzJ4d4t"
            "6ASII5hybbAaZh6dWkKbew4KfW3lR2gqotHgmCYEhxgl7RTGNF61rUW0VsHIETaFt/JxE/+uwBbCEf4dAYgihagYcGlTktBWfVDJ"
            "a8KK11UysGBVYRin/sqbj1EdQG3Q0QaKcuioAVw0gV55CEoBf4M+Qay+ClYYHQaR43Q7vaN2h339NXtWzHO+XCRyhzVhxN+hwY6e"
            "YKt7uBSrKr+5NQSJ2ZHvBqzXATyQCKr170Ez7wGUI/j/2Uv898VRpzRtK5RWS86W+LyI0b8nMgzZMabtkDZN7i08sLB1iw4EhBvS"
            "pgLjeEGUTQ8G/v12d7Zhb39gbz/9xBqWtpwfBg8lMm6a7FK8lESEVw8FuTZ3xY/FphLLr4vnc0WjsG9xTpZkRkENVAU8fiZmfl8C"
            "hIpEiQ8HaHA5Ng7FlcQcC2m6A89J9hNnaeA5fF4YzWJphbRpRnv6sSMHhl/5PZYa2mTfyzsSf+IA1Q9oKj9oLWxsXmZ10EjFV0Nv"
            "KxgXB5NgzqPATWVj2Y9S0fJDKIc3hMWX08YR+pLpZABUDC+Do+WXBGBXDYjodNQNf2GOE3q2+EE4IJeEq0MbLG4qqlOxdJcLnWrq"
            "5QvMn8VvGhMYhDgoWYEidsPedI4EEHk0qnEy6k1PnYUaR1DNqZyH6v5T2aGC8rLGo2KQhaRwoPcTgRcfUAF3TToZLdf1UplHlqmD"
            "HpsCiVsPrZMBF8KEAX+jtToOch9x0gvJd1qxWy/3s2sTEr7RIc3JxuCONgOc/kGrMJt7SXhnqWB8cOvIgCmKKxBUqVIQ6E37eOqv"
            "/uJoOb2VY4TUt2WqN7tM9Q5T4x6dDWR0W3uvvH/KbzWedV/giowjrtks2/wrdPiFdX2c+Ik/Dpcg+WTHrzpDXHVe1lVGUwow8LJ1"
            "knCl1DWKqvV7GmY047C05sFUniNFUunOkZYbdVBzB4nPuuNO9n8PNUKioazGDOSkNqDobHoLQumCXis3l/QsOWVbUmLoult1Gc2/"
            "NlFt7ab+jpS64/efhqK9wYMdJloFEtoGGh88TCYwpps2/u0ON5VUOtHBwYN42BRDBGuzfNyQJuBx4g0e+F9kBkEox61CLq+cD3ye"
            "WBbVzV5JeiLPJ9Bd50W2z4p2NQXh0sEwq9RjUcMrpwNpepwrhpGrMgTbkj/ET2FGba7UOq/MT3IuaoeR87zTaXIwnaYB/PAQz5Ph"
            "9aCgt0xRWoaoB4Dy19O8vPCFe28crOmFfcSHzCSaEEZ0lJdg3xmoWDN5uZgR5b9hXaQPf6dX1fkwnisdW1RrGc0UEATZ9O6Wila8"
            "PwYJvgFdnE5L098i1Tvt5/AvffxGjHOcOfSQhPAFKQ4fm4StK00ZaeuVhTdAVp/a74jE784dJeqbTFF+UAyC4j40xyTndekdWuOi"
            "w0weLERmPU/s5rRpgComDMVFiNvh78WRG6bNqx++IXwVwh2xzTWk3EBKJul1tcxJnqlZfLP5U4QRwSmGQTZHq4BMDXp6PKFdLgMu"
            "Z5oyPuehflN2hvFJT/miQD08jRZ67GArV43iBbmzSbEqBcjRm4H6pVYUVU6sXz0Ib1tbJSB17VUjqbsA79kJxWC7u6KK1rRoBTU0"
            "m1Msvru5YjbUdNAGymzOsh7w3ZWZ3B5FsPimNl5YB4ZZO/DXLePlb0PKr8fInKY4TYrW6S2s8CCFUQCqOuY0Nuto36Cmo4NvoQyt"
            "LgyaJ6EsCgqw8hPAlI9aRSEn6My6TK8mPkCtK31XrjIVz2m+DhmdIT6lzYBy/sLinvNLBWANN3sBlrfWzcGD9sNqQv5zKfxTrFzq"
            "SGk0FWmPXIRGadmO0KKWRJhmyf83rGTQFi6pLWtbI/IjZCiRQyzPuEYcdONVXJ6AOUrlky+LBGQZWgHD1V8uhcSmZoSg1n21U9K9"
            "gJMBR9pFrbBtgzG1qviJpx4HvQUsLzZOkt2FKIkel7ri9HhnSo68Qt0ZlBUbRFHXhpp4+v5stgzKQlz28YaOKpWtVd3HN3hyNcax"
            "xyLc1RiWXQlm8WmQi+IUitpRHFMdeDj9BpaiGwqoY4taQL16UswNzT50vXfaPZj37Rd1x7d4UFgtfbP1cuk40KTblECaUveW654e"
            "laahedZza0DP/JUCjVeRZBL2FpDLOJrXwePRYsnZDpGhydtp8p7U1ZzE0+1x5hsedSzizASuGmSmxupayQN/n1AtHz6KN99EIEdv"
            "eMSZD69bBzzL1/sBh15ZY9uPaGuZbQ8Xl8PGNBBbSlH4uEziLeV5GNnWlfpapVCyqLw7jGwLJwtUd4STzbDyjT2sXB9eJn6pr1AN"
            "MBMP2CvUZPsKaSvPY+KLBQ6v6BuZLcAfKKsd162DgsLYBmOFmQtEVjuEFbWvlIAoaWMNR6LlunwPl4gvk/tDX89KsKAhCyjETQLC"
            "5x1gxPJ3xRcuWvYwt5xwaPRZikd3OBzvJnvuYpIvrhfQx+Ij/MJvm3Laz4pbFyLQzoFYxG6xuEqaiqJlQ9Ex+1rU4/0tflf7DIiL"
            "ngq7is7qKIJhoLP462XuwftSTIxuFeoKq03dl4C7y+iOmvbtIpwsnAZ/3XB1S4sb+P6diJNlwUSNl8pf558W8Tol38KzFx2M/0Bv"
            "tpX7Hv0ERicLyxLUQiAijP29h6FCb7yezoMi9qac9lzngxURKDAPdHXW4vRAJ0FfM4/8BJMWaLbYQ5KgTJZjl7oiZ0L4fmBSqb9n"
            "4OoH6tqQXWCXMSKlclrHAXQxEH18oD8b3C5vNHsoqN1v92abBWJhC1k92IZAVOG0dfEONXnoD63GnCKPClSZkq5mCCtBvdLJWCoE"
            "kuHB+knFQywj8+VAyEH5OGKHU+57LfCJIDUmKUk2rFTMDksSnlIt2kacBlAsIa3bb3PuysTdt7JEQ3qI9X7yMDytasbxFcL429IL"
            "efxPzdfvyydA1fl0DrTDtsnn2MZtOATF0byE8pqispJe2iBWzjEugtGkwducmOVdepoGX92odxun10GaFYC0lyVICd0RhwHigd3T"
            "7la8s4XDh3qi2Vp5pyaBQUmWZLc9BGV2GENY4l5sPNHtOq1Cyb7D9CtPbuDIyINnmHXc6Tm9E4YUxTuBZgFqUw4f0NLCRkoaTkAs"
            "b7GD8F5J0BXwTjo84L66IWQlzCIBoGIZ7QQwNjONrzrDg1IqK15tKO45hLWVVHrWcZt0xaG471C977rs//7v/2PeG1l/XaRpM/or"
            "z0+R46+0lQ1WWrH4gprEvoMV7dvnfCJ3ieResTaN3WEZILc+lDHFb5tyREuPtKfQsOP4IU7rKITmV2Andp6jofgK/qVZ54ybrtv2"
            "M4SFOojV1pPZuIUFmcYrjy6Gc0Q71Qhj1eWHxiF3qaAYyWMPD/OwjLFnSSOkvMR9sv8NbsP5OqB/LftZpOweFAZidWkrDLGB9myB"
            "Js2ogXqqFiLGrUu/3Zq2asl/tiSrimEaqOzpShEZEhN/qwWKCFmRCL99D6Uaor6FeoYA+gbjCtWkZalw8TE3bZYDy0GjtPpzPlRq"
            "eFHHlUZK/6D2UMkyVIuPt2/ZBwmcTiVRTeY1MDpJj5aNmKII/6zjJy9Sra+zjujBK0I3lvsvxLWL4pZFyjKi2GME89xzrPf/gLqH"
            "X/Hmnnp8YVHY1q5Eke9XsnzHRSX3+eUXVTKh9lVQsrJPwm5HccptI9zvTo1CahFBdvSTVNgKV6kSlqPVVWDCAl73138z0Bz5RKXZ"
            "jOdPiHisZlFhOEekVojlCO9U06AVAc1up/SlJIFt11iJ+5rEhVUDhUhJ3i8NTVIbPjEvzd4kJecF1a6UqbompLDY5Zwg93XE6AQQ"
            "WCvE2YN8XUctHEMNjXV0HcW3UWMIturYMvV11QtVYGFXO3TODG7Mvhq6pQ6UmcGRyhYPTf+hEolfxnMPxfa9S2e0dvo1G7HtZ842"
            "rk4TaRIePmhWLhqIhc2xcflZrw86NlAB8wqEwrcZWgxG3gbSfPAgHRVq6K5aZgf6Q7ffPpptauGg404Hg6P7aCDLdPBQTFKa2jDj"
            "43WCR8dePV2mT4dgzwabht2VVmezljR+aVtn9Q6B4k4b4kWuPlo9Yopi3LOjfm5xZmkgbY4xQTwFb4drTDiL1I7Rh2vp7jLB3qBn"
            "6Tnf53XdZDdanr4xFUTwx90c6Ee+mZ2vQYGOj9sWnMJsLL6HwrwpCucSt4Crcwgb1+cQXT3iVO1l4QAqzfTdCU/makP5ScEqye/5"
            "iZNOdRs3dzBqfUY11gwiSunq/lviMgFdjt+JjuaTHKKKM1N+EVsASvy83RFaNMHdD1qT3ykHQxV9zfVQ1LCdNSKYwXAW0XUbZviU"
            "2i65aM1ucPTKc7UORw2/reQwEdSN9pQcpA9GcRGq73NfjimBGiSuG33NVVQqoMfs+/oqXipX4Fq4tc0+kPPbVslwhRsyyFKlOKPE"
            "M5o0xE2pjuaNp/QdMZBb+ZGjU8yrbYjw+1m1mVcqqgR7MFEdVe+asESXypumDFQxX5RKC3aAYuKp+L4pZ0FIxYGzyq48yVPd+Vta"
            "6fWFfsj9GIOH0ojzRfUflYxGWpPNkZZFgXiDB47d1VNJ/adD/IRL4kA5oDPaKZHBe0H3wYPBAo/IhZTpWp64HrM6g1CDBtmJl1mB"
            "rQ2ULl2ibZbGTXFQprp7zPt75cihBugQeRqAPoGXImOtv0LhPI7mb4PDcqpHbd3Eh75j5XdrFuQM9N8mOzs9PWWXJxefL9nneNlm"
            "z44w9Nxm3R4sEgn8ffb8+YsW/PviZZO9DiZt1uv0jspNYEbcZOFHEUwKaIBSaLiBo38pM/A2ibOvQFFZPX0lF8vdL9LwPSkOgFBQ"
            "weK0bQhvClJpRvsK0kkUYSZgFOTPOxQTvel5cheDKFyVljJNqi8ctFpGVYUKZqpcX0uB21LLmpXWN2zE2rrWFLO+YQBuqetbKvrl"
            "WnVpaiQ0KbXBBCuzrPpSBNmkE9crMv+G57d56p5a65ZWI2VOLoZxyu8D02oYm0JrdplqLVcUgQerMv84YfBFQuH3EA6/bQbvM5P3"
            "n6lfNmPts26fOfTbZiCxZvVVDWNZt8txawq1y+w/ZFHh+9ZQJyk2sJWKCNUFYI2xoAq66e9tUj0Dg3SVLAOwz2pVSlvslXRM24d6"
            "sV+vq6k0T11XU7xX1dX2EkKW+721MReRGj6odEE83hhgjnFxAtsOe6rWjiqy3kX+eA3X6UcFqOKl61Qdu/C0JavXtFg6RUDkkGgn"
            "kouyNLapbE8/blsBFkXU70qh33HIv5wD6xhlc3BwUEnUpZOKg2iyWPnptSVexOfJHW5L2n1GFGeYvrF/nn+Zx7Sjl/atwPCcfj5+"
            "5739+Ml7dypEBJ06tqY74rSzdNXNrXgwgDxVl1fAruMeCIwAc6DPtp8c8CmN6XpzIU7w3gF/ec+DmE/Ym2WcnHAnFXv7/vgkO5zB"
            "zIB/U8rjffPpgl9UkAT+Nft8fvxenRpQ2QqLW1uvg/tMJmtrXXPFfgz5m7MBlTo/vfA+wT+nlxdtrC39vo/YH2xJK+3unVVaTXel"
            "up320X6ZrgfSV5UGWb2fig7iAPrIEzAkrYz0blVA3GWgkWbH6RriYC2twpUENtTujaP9fTxDh8aXTRbr6JrCu3gaPVAUr/7lN9GH"
            "d8GS+aC/4AVf3c7LTsIi9Jixjx/fZ6z7HLe5XwbZ0meXRwd6yIHDLLakhZE84JBP+5d4zoBw+RXb+eUWNdzBxL8t4Mut67q6n/5O"
            "DRWGznGo5Awrzmh6XILyV3gw/2pdpN146kysu6t+k/WpA0eqHXdI2b+UDt3k9ONJKarr5oH0u11z2nKS3YNASuMI4Fnzv7WitPnb"
            "w1kp0lNIVcqqgXVYBjJvle3I29eyDTRXaSFr3LILdGcqS4mW+1Pti52au6gnKCG9KE6dlx7zELsdykOUQTA5+BpdOenHlWPjKidx"
            "YPRQDBGeHInHDk8lfsbZG4w/7EeJ6rlxgK8l74wcNatqhEEQQ9868+p5qSDQZoLpLhiV5sWb7NVzrcp85U9KIhrW9HCFyjl9cxZ8"
            "0zlOzHCaLwa3zeJ0UEnUghEnvBa5viUcntoiwImwIk/B7hvztFs3MbsuOumMk63uvnyK2j3nQv4XQrdqMHBKoG5SUm+JMPC+dPxp"
            "Y8W3UpGgNj2sOA7PKh5NGj5LFf7BUmOWFN5exe80+4PWi6bkHMyHKtfk4643VXDCVeXr0FobuCyREw+dpGLsK35amGV0uspqXPSI"
            "Tz0Tsc1BjZq7t6W2t5XW4CzT6LPd28/rD/opzk7SIIs50SDdTokdrcB247Ch6VjCqQ1vCjUYtV7aN+v5ICthWgEUpeLKw9PVJRDa"
            "0STYJe0lejTSvKzuyG+zIEXltTiTbbuCegKqNigaGXIc3o4yxbu0EbsRO3/NJmvMKvbnePxVzpL1GLRGPMVqxI+xy7ybIz0F75B2"
            "A3H8ssPiRg7Ait9tPzARRBHfoDoPWv833kPR7w03GI37YQS0LWexPTSI0GRoc/8IJfFmxIKzhkKCEVYIlN/NilsVBXBqvKEYe4a3"
            "Qhen/qpidGRLHtzlDsCL8erJQWOdz1ovG66r+g4U5V3neQ2gPy/iKZ5H/rAR1yxymutvkH3+nvA3nBfWqQKEBP4tsDRKIkjhARQt"
            "PI6aDXHrJOPNMtGWINw4SWCgZ7M6FYi7AbYWQQ3p7x6/FwXwTeNbrsMT6tWNjdA1Ki31+EqnrDo8lkLIA1n+ioAMjR3N/FwBjLlJ"
            "DLAK3fVrfhLQSiFKSQqpA/njTAT0RfkrDcwQ1SGRrMobMr9qigASaKWux5iRc95Pnne8ZEIn/Em3of4ObwqhgnRliPXLLzN6VY2+"
            "C3yItbBdt7LBX/THXqKqRupMUE+cFV36VqEKfy2VQ9T3eAYGrqWK5LQSqF81qRdcV8xFXR0pqq6/qIFQXf+KiWPGzwoRRGIEV1dd"
            "8JgFMYWXn7/Oy/FJXbzUlyikllm8kBX2GthtoLYnyVOoO5yWTfbCtWyo4h+t0QsFUiMZ8ZIOeYUXRT2rgbzCjS02yHzJ9OLrRt+y"
            "vcRGG1z0a4hQ3XlCTkHFJjivBD9hinin87ymisEaohZyEtbS6rimLuDNVrk3no5Th7JsYFkG1TmkB+l0QrMpuONdlSk25v2NQpJr"
            "xxyQUw/3kQlb3nWlfDfpLPYO4o7/isRvtFp8yYVRwwWn8fMfaO8LoSOUpz+ImzLRaGk8FND63+D+pAeouVHLtn4KQwjYofOpyXLc"
            "eu9ylyumtk1CGq0ev+1tuXT0XpX7RJvBSdiG+tkhoccRuhIYTcKrzhBx6s7wZD/1sitfDhvlzkNvMEr/8PPP4hoP9NA8IOTNZlMm"
            "Ay884p9HhrdXHofPveLZerXywQwV2pGjn8gpFTWiJy9XVe9K93qBbvUXBJyxUVVlBrVMwCH1adRko0/np5/OP56cXlycfXjrnZ28"
            "9z4fefDu4/llezUdcUfjKKetWTaAbehyodFt9/jvRAgWGvFTncFHZ2rJMjRTCy+wprlwzZtf9Z4I7YZr5UUZUGfRt6WX0VVzTTGC"
            "YrpapHzSWRmX4osozlcMjE1dFdLpq+rpiI49r0BlDfCdLZeti5OPn07ZzRF7Lw6K/QHU4WUIC+o5MYxup+jPX33FfhKhTvYmBPsa"
            "9388ATziPJ7EuuE0a7TY11+rwudyAep//TXwr+jt1VMVOJ0JaE+HV0+RaZ8ONyPMUt1akNIpoKRbafgYjLUQzxEEIwObfL32l61x"
            "ilojG3XvuiP2DTtqUWoM+6n1AWg2unrWg8XnqMm6vZe4MQjs4ufd3hBLvmQjcdykB0VHdP7kKsZIfcackTh9kobuKWlNT/G4lX5z"
            "MyoYyCwlLLpVuFwik0D5p63WU3fzHmZGlvh5CNji4UIwkyxn7Y+Mk0F5h9GyWucBoPPiqHMHnAaQ3n78NHjWcznJOZvy5ktmu2pe"
            "hgXwJc5io9LKWmNVV3yWFN3C2MKIxRFKLjlJnnJTGcuAYQyFRnqnqE+SOSV7UUeK7o3u1zdHvU6Cj7yr+HRy/gbl9EPvW1jwYUSf"
            "wd+j3gYJu9eZlc6ocmrkCAHKGLjbFMd20k1vrRO0HdnF5SlUFBvMkGPE89EI9xTEsBzGUTgBsXjy49kn9sPr1g/nI9ptfY2LbQ6s"
            "7Sfs5Ky9Zd7RBS4tccfWD1JA4KWe8AHZsCIGR+wmU/a1Wwf6H/IiSvYPxjsDf1Fjgb9vzp93OLbw418/aj9+/Hh5rH6814v96ckb"
            "+Ww202+1Wkz9gX/7e/0RQMSOPlwJDSH4B36W7zyIaIfilI3v5X1Yh+k6si8uyb2GGqgb42AeRg+wGq2Xfrp5WC5T+m9jllqggDRe"
            "Sco9EZR7Iij3hFPuCafZE06tJ5xOT9iffgYS/fxzPfBhsXUdzA00RPVr3ovFQaVal0JLYhXCKMFa6KSN7DrEiGrJ27maqg0UMEIj"
            "urltRKSHfzrwv6gGkliCfcptcZy3MGldWdj8p6TtVgzgFfcr1DoVque5F8sm+a8ybzleintvFSDh1WnQ7eOayTqxFSanD5qgrYZW"
            "NPIm4jQsVbBQ4ekQrULuph6tyIVivRKrNzx7hWGMhzPZv3iT8NVz/EwaXvkMovu4DN8cOg2kbnM3mtZPWTAvrO9G+a6xOmAcwz0g"
            "iq6UwGr9st37uYi3UXABKykSRzNNKmftbR2CqtehPBQWv8TWIflltld7v8x24V2adpydaebBCqmeH4AbMaH2gViNnogp6Gmhnlbq"
            "K+G3oemns2n+e3KpuTMX8Mn/K/Bo3dW0i3gL9WwcapJntY34vwN/mq3B8Odfwp0mFGDGIJvwiz+BE9sgCJd4O2nDwystGz97DV2y"
            "8qKTnSWhnYLnH3gbG1gMHybqibj9CXF7Tg/IXPSwkA8r+Qm7uoFFFJZRV2kGeCoWNnBVrKeIBrxSazsKfDw5UboK7DabtqDCVJVQ"
            "zXBVOZVPqWjnChA7UTYl4Hy5SOP1fAFaerlq+fc/mAYD9LNwFUQZ5dL8Q2ro8LTif0C1hn8/yZwd5rz/wTVUr8eqX1rVoen2TfmB"
            "fykqFuQLge5dGYQb2o/+K+Sd5dQZlHkEWcg/An/1lGKlYNvdyRc8qkp2IYg68bJsyQyr2xjE2TaiwqpSWn5Bg8V4oQck6UvDlkKq"
            "eyK2ez0abps7MCiA0/g5arTxDmRnRScv4W88h7sU1qm0sd1nUtcG/HRt0LnPSG0+q4LN1ui9+/KLbrQ9G/miX7qtycx242ciSYeU"
            "Klk9MZjX2RZnPBUdyqouEn+S4tYuPDoLb2kIMjQaNI+IvAATZiypiBlPkuKHijJxDPz/B/fp0B0iGGJySpe0NMt3tLgHRXriTaCu"
            "VVGjRvslC6QogkqpoeqeLfWq8KLrRzNrYMOsFJXRb32q2xNQt72gEitCQLY4beFyLXVRXvlUc9CUDf3y2dLFV1vLIouFaAl2jk8n"
            "WvhTWxZqcca1AbWS45ZQMAdpU1q41YG4yP3qONzKBNDuGKKzcoumNmJb7OBB4ctNPnqL1p7lVmfabqldV72O5F0cgbFvsvZmmuqF"
            "NPqxMeUzbHVKPjQUj4qU5ObOzA7WENdNZPE6pcSOhoFAY1OipyQnvwlb9Y7JCi2sbvHEysuDTXpYL8Y2z7jgNxm/AUb6EOdvMILF"
            "rzMu7c37EG8bWp5hQI4wMXc2f2TpOoI1HgeCC9vDccxnt7jtWE3jduPAdq9Q5qXBXBfxVdGsBSNFYgAwWQPTYZDS4tVGD7FVLP1+"
            "OZ1K1ub3m5U1G8JM7vIqfwM+gU+KZ0qf0wBdfSHpAphFYN+PJm/UAMUGRD9lv1dPCKAdM9xVWwWzUZE4GXwQSuHgUXnphTwp3YMy"
            "0NPQtVT04tCzanaRprUNrnhkYqjkOe6705q3xUaLfNFBd3u9Z/qFztsjOZwBVf0qTWQ4pyij36q080YlYIhpuF41HkWpMfFHpt+N"
            "Xnv/0tZLhpRmIZLm+X0t4qVbdMMswF+JG+0CoDk/K82P7h2+aMIMyLvfUjJFnPfQtm7chNk0jcn+aVyHeR6KU9cbazwLBk8ObvCQ"
            "JkEwUaA2Mjr2U2uDQ4EG0AvWmPrQgmgx63W8btcOr3pvttLq6q57kvodF4x4yjG/DVtVPMV3fwvS+ALMb1k5M6qh1U+LT1HrTER2"
            "L4K50A3joimVOUX8x5Ww848fL73XZ+fIlvb0s4biWBFkbZSievVbBIyMPHux4nh5cRchhSukeuzUKr/WxJAv2MbGnbLWhbR2d7MM"
            "zVVEuJC2fGvkIs+TrH94OAe1ej0G/l4dPm63ZMO2i9qox06jBV0Yz85WGOFDOzzFT2BPI5u+B1bDYOfnEF/9TluwVV6pjDsihnrc"
            "sXvX1aOOGHTEmOOLoyZGHDHgiPFGCjdq0UY92GhrUS5LHtSYRytQSup3aTZwhZriNd61y11x3AO2/zvsxTYBarE1e/ubclawDC1b"
            "eYosGpFBq5s49pK35ZK3tpJ4T9pshVRsiACjrUdm9m7N0lHQPZ1hf6/omg0uKicoKrmEh4+WI8bJbYdYZJMwuW+HmD2dxGj+tD8B"
            "kyVn6gWIkmU873boIjobsirGiEPn49KJ2GAieGc79QuFcosape0ONmz4MqwiwaKvLeDl7bO6aISCxu/KFlSVJtHX5G4lURwWEA/d"
            "E16W8NVV01L54tlnDvkvrsTvYZMVyyram3giWHdoJLLRYmtUhN9DfRm2V1SLc1FXvRqWFm++bF91m6xHu55ALr1ospcGvGKBLwDS"
            "O4LGnyygvi3DKXSDAk7xbmhoD1rnnpkobYrY5UTugOMqjBGknOib304+vj498S4+nZ5c2M7DVhbtBQYjuRVGR7MJre/pA0HbPLXZ"
            "VrUhSIUERkdvklfFPXrF4c4eOczwmrxlOL5J7lpYzrXhWEERSmLimawlugqif7kMpu6XY5rd5P5Ndyeyoth+uPLChK54/AJszbth"
            "aMujrgyWb7BJqAAl8/HCmIfPs+ArJUUyf2EoyDR+AUbP2teIpt2ALpw1SW0mv+qOTxknpez7ZM/s+4o7CoE9Isi9I3O5MiVY6eoj"
            "cgPiiD4onDlJ68ev2FkuxeeVoOqQHGTYA2sFQzAbdSybTvgQNzkfNwXYpqFz29Gyn86KWwkx65XC8pVteUT9SLtQgIpZR8hSDG8c"
            "qJ71iIYsFn59+ub4p3dgGRxfHl+cXnrvj//qnbw7+3RBQyq72SnxQ/XkR22CGItTddCn+LHJpjCa+CdLQMPGnXWZF06x72b9Kw54"
            "aOssMhZBkxm65NOlN3WnrmizkPxtu2wIpnIw+kwSQ2Ra9OXgy7yUfpGUYu6XkQKBQgo8lZj2jk0bm0ewbqqdr29sVK16IORkoUwb"
            "Ox/as2qFRGrWGWk7eNoyRvqdyMJXzkW9sPztw/PYm5Qtpxg/8mZl2xHSMmeuABFGk+V6qr7U1He33YGly3IJTrkFuO3fr8VKFcTz"
            "GKx+g9p2gQfj8S/oCAj85eeT95/xfG6R72UnJHI+zcQBn7LWQtnCT6d4YnfH/h2TjahMNujaS6g9tXvYHfxI4hRQ37c0WkX84gUK"
            "H9UUyviJQIMthwGJy8JhemQYgETxBIKr5mxVwpO+C/lWS2DctIeSMEgHXCJaS+bpOsLN1944vguy2gNd7VJOBUNRssLcQ6+XF0fe"
            "dNfgI24o4gZC8m0rOOD8ZS9DgQOMyYDhOxCS3l6ycMsPiscavlGbHAeT6vGRRil+9n1zl6jZfva9Mf8G6qmGKnY/toEZWMkDZS/b"
            "y+zhzTXGex0RcvVMiSVg+DWRJt7UQFRqxMBQUfZhvv1Xsd+ieUHpXWrX4xfIL10cSwcbFGoRGjrcx1yjDyFluIXKi/1n0Hcar48/"
            "n120ep3uty3hbn+c5sP78t9R65EO+6rKA1/sI6SqDJjNt69ujuHrmFzOmK6RbFFUdq8NOFSe3C+GaNatC1hul1bwCDEu+z2QD/+m"
            "0n4PuWwS+N9LdP+PoP1dBK0ltqeF9HYKX+EsZabkLiDII+B0n+R/Cct0DJDEvVf/I67/M4rrPL3fxi9KjiOv7iHGS2embNXw97YF"
            "ueSH9uc0QAN9nvDpWJ5Z2ieRP9ioBy3GfSDHfwsOe68+j1iB9l+F9lqJ9lyN9lyR9l2VvmBletTqZF+hgrtJkOTMWafLZThuB5j+"
            "1f7p/B3lgTXZZbgKYFDFr5M4ioIJpjnQC5f5GQLYw3s8xPPwMHDXZ0qwvb1k0/g2ooNw15HKV8ULRe8mG/ePfEMYuZhFlfYezmUh"
            "pGvp9WVHNfPsrLJUry9qSvstyFRXgfrCttXh/cfLizpKAq2RkjUgN/+jraijVWh77qCu2MEeLfA6xmEp/JVIe6c8dg/nNE7sm12H"
            "slLOTTX9nc80ZHD17TidrzET4xP+0vyu04BvTcUbARu//+b9hpZol7T96RT7Rog4DZ73CXOVTsikpCFxYdWggWmgmFS3iEGuYjog"
            "efdQ9wmEIUslhnWQ5enCOnDMrQ/TYKpJhWpFigNVqiq8DvNVcngzWck8QJ4ViXXkpp+v1OZlWjzZE+bjbuBpmE1ivPKnpl0s5MlC"
            "0rGH2q8/4WODRwoHXg6oN+pwzwLM9aFFHmtGyEaDxjeNAv+rxuG1P58vg8Mwwl0/tfTj6Ahh4cnkukfgYgIQOsXjQJAqT72xj8W2"
            "iqDsf0FFrsx8cUXq5RfUlukVX1K3sOYfWVFlTnxRq/ykd563nnkiBdYOQcyKS3k7+AJKpcUpysxZCZnRbcE86dLVtpRW3QJ5Un/J"
            "bR1q/KR5iQ2dmCOx6b6onfWoC9EuLH5pgb12p1M788yrq631v62rXNwjba13VMs2eBbaF9ZFBZAym1XHRQapDUpvKwp0kZm9Xl21"
            "pZKudByRViNo1bYlNknQVY411btbqqtLJ2vqdtqvXr2qbVvksVlrqlNzLUMbgNEFS0Vtm8/rW4QV4Lqun1tanFMKJCdWbbPd2nZn"
            "cw+zDXfUr63Osx9tzHD2/q3347Zqt7XV/rJt2lLKo63m5fnx2QfKhMDz7mvZgm6h4VnzGQ3xI1YoqsUT+e3iD/5JfUxTrRfDlZC2"
            "HQWtX1u0lyiuAgMNDzHZ3c4MQ6e1iNIttVry5aMIJTes+KvkyyqOZ90Xj6uJYevbOL2GJeaRwkle7WlfBbYsAgF55yxNdXov1Dp4"
            "UmyIEolgT1gmEsFxBwubr/10WtMEr/E4QvA6/CaNx63yoqZQK0En1rTKr79Eq8RVh6/oi3hdjEtJvLxA8SKoJdxxSByZds2c4A66"
            "rykJ3ICsneFyC9mjNSulg1s0adoNI1Ov6GINkX914dZKK8o5rVPMSZYsp0k99Shj26hdZTVC6+T8TT0WMkvcVlu/IGTbGMqzZ6oQ"
            "Ok22CJbJoPERZhBmeVByCJvghZfFLme17cihc/zVQAoomVs7KCU362+UlQUULiR3Qd8uIWtygR45W3kw/zd2jEPgnaqDuL0zpX1z"
            "jzT+aJtpdh/liyAPJ162iq+DLwFh7lTdBkE4U5J2yYMizxNA5XZ/l4ptGxOChDIV+OqkAXKC0d5lvGpB2vDcHCc3rasdKkD3tew4"
            "UMC80clyUsFjd8CrLeQ8wRR33VK4TTlXyKmihbUUrjhNU365VylDmNpvcgq41luhCEsF6Uq72Ek79aSEkeHlqR7Put/pEMoNiRia"
            "KdyIrflK7dseKPzMAsZGkoHqT/mIHoFhQbk4pc1zB9BJjwIPnkeRE88je9YTCSXEoO7B/wM+u6aj"
        ),
    },
}


def decode_embedded_file(rel_path: str) -> bytes:
    """Decodes and SHA-256 verifies a single embedded source file."""
    spec = EMBEDDED_FILES[rel_path]
    raw = zlib.decompress(base64.b64decode(spec["zlib_b64"].encode("ascii")))
    actual_sha = hashlib.sha256(raw).hexdigest()
    if actual_sha != spec["sha256"]:
        raise RuntimeError(
            f"Embedded payload checksum mismatch for {rel_path}: expected {spec['sha256']}, got {actual_sha}"
        )
    return raw


def materialize_embedded_files(repo_dir: Path) -> List[Path]:
    """Writes all embedded PreprocessingICM modules into `repo_dir` with SHA-256 verification."""
    written: List[Path] = []
    for rel_path in EMBEDDED_FILES:
        dst = repo_dir / rel_path
        dst.parent.mkdir(parents=True, exist_ok=True)
        raw = decode_embedded_file(rel_path)
        dst.write_bytes(raw)
        written.append(dst)
        print(f"[Bootstrap] Materialized {rel_path} ({len(raw):,} bytes, sha256={EMBEDDED_FILES[rel_path]['sha256'][:12]})", flush=True)
    return written


def ensure_system_dependencies() -> None:
    """Ensures `ffmpeg`/`ffprobe` and required Python libraries are available on Kaggle."""
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        print("[Bootstrap] Installing ffmpeg via apt-get ...", flush=True)
        subprocess.run(["apt-get", "update", "-qq"], check=False)
        subprocess.run(["apt-get", "install", "-y", "-qq", "ffmpeg"], check=True)

    pip_pkgs: List[str] = []
    for mod_name, pkg_name in (
        ("scipy", "scipy"),
        ("ultralytics", "ultralytics"),
        ("pycocotools", "pycocotools"),
    ):
        try:
            __import__(mod_name)
        except Exception:
            pip_pkgs.append(pkg_name)
    if pip_pkgs:
        print(f"[Bootstrap] Installing Python packages: {pip_pkgs} ...", flush=True)
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "--quiet", "--no-input", *pip_pkgs],
            check=False,
        )


def patch_cloned_repo_for_py311(repo_dir: Path) -> bool:
    """
    Idempotently patches PEP 701 nested double-quoted f-strings in `vcm_datasets/vcm_video_datasets.py`
    so cloned `wagur1/tscope-v4` runs cleanly on Kaggle Python 3.10 / 3.11 runtimes (commit 16e8f74).
    """
    ds_file = repo_dir / "vcm_datasets" / "vcm_video_datasets.py"
    if not ds_file.is_file():
        return False
    src = ds_file.read_text(encoding="utf-8")
    patched = src.replace('_NON_DIGIT_RE.sub("", path.stem)', "_NON_DIGIT_RE.sub('', path.stem)")
    if patched != src:
        ds_file.write_text(patched, encoding="utf-8")
        print("[Bootstrap] Applied Python 3.10/3.11 f-string compatibility patch to vcm_video_datasets.py", flush=True)
        return True
    return False


def prepare_repo(repo_dir: Path) -> Path:
    """Clones `wagur1/tscope-v4` (if needed), applies Py3.11 compat patch, and overlays embedded files."""
    override_dir = os.environ.get("TSCOPE_REPO_DIR", "").strip()
    if override_dir and Path(override_dir).is_dir():
        target = Path(override_dir).resolve()
        print(f"[Bootstrap] Using TSCOPE_REPO_DIR={target}", flush=True)
        patch_cloned_repo_for_py311(target)
        materialize_embedded_files(target)
        return target

    if not (repo_dir / "video_codecs" / "hybrid_x265_ste.py").is_file():
        if repo_dir.exists():
            shutil.rmtree(repo_dir)
        print(f"[Bootstrap] Cloning {REPO_CLONE_URL} -> {repo_dir} ...", flush=True)
        subprocess.run(["git", "clone", "--depth", "1", REPO_CLONE_URL, str(repo_dir)], check=True)

    patch_cloned_repo_for_py311(repo_dir)
    materialize_embedded_files(repo_dir)
    return repo_dir


def patch_ffmpeg_stderr_quiet(repo_dir: Path) -> bool:
    """Suppresses harmless Docker libnuma set_mempolicy stderr spam while keeping stderr on CalledProcessError."""
    ste_file = repo_dir / "video_codecs" / "hybrid_x265_ste.py"
    if not ste_file.is_file():
        return False
    src = ste_file.read_text(encoding="utf-8")
    patched = src.replace(
        "subprocess.run(cmd_enc, check=True)",
        "subprocess.run(cmd_enc, check=True, stderr=subprocess.PIPE)",
    ).replace(
        "subprocess.run(cmd_dec, check=True)",
        "subprocess.run(cmd_dec, check=True, stderr=subprocess.PIPE)",
    )
    if patched != src:
        ste_file.write_text(patched, encoding="utf-8")
        print("[Bootstrap] Patched hybrid_x265_ste.py to suppress harmless set_mempolicy stderr spam.", flush=True)
        return True
    return False


def stage_part1_resume_artifacts(out_dir: Path) -> Path:
    """Locates Part 1 trained best_ema.pt and completed Det+MOT JSONs under /kaggle/input and stages into out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    input_root = Path(os.environ.get("PREPROC_ICM_INPUT_ROOT", "/kaggle/input"))
    ckpt_candidates = sorted(input_root.rglob("best_ema.pt")) if input_root.exists() else []
    if not ckpt_candidates:
        raise FileNotFoundError(
            f"Could not locate Part 1 best_ema.pt under {input_root}; ensure baooo25r/t-scope-v4-part1-resume-cache is attached."
        )
    src_ckpt = ckpt_candidates[0]
    cache_dir = src_ckpt.parent
    print(f"[Part2 Resume] Found Part 1 checkpoint & cache at: {cache_dir}", flush=True)

    dst_ckpt = out_dir / "best_ema.pt"
    shutil.copy2(src_ckpt, dst_ckpt)

    copy_names = [
        "train_metrics.json",
        "eval_complexity_preprocessing_icm.json",
        "eval_mot17_x265_ldp.json",
        "eval_mot20_x265_ldp.json",
        "eval_visdrone_x265_ldp.json",
        "eval_kitti_val_x265_ldp.json",
    ]
    staged = []
    for fname in copy_names:
        src_f = cache_dir / fname
        if src_f.is_file():
            shutil.copy2(src_f, out_dir / fname)
            staged.append(fname)
    print(f"[Part2 Resume] Staged Part 1 artifacts into {out_dir}: {staged}", flush=True)
    return dst_ckpt


def build_runner_command(repo_dir: Path, out_dir: Path, cache_dir: Path, eval_ckpt: Path) -> List[str]:
    """Constructs Part 2 eval-only CLI invocation resuming from Part 1 Det+MOT JSONs and running InstSeg."""
    datasets = os.environ.get(
        "PREPROC_ICM_DATASETS",
        "mot17 mot20 visdrone kitti_val kitti_mots davis mots20_11",
    ).split()
    codecs = os.environ.get("PREPROC_ICM_CODECS", "x265_ldp").split()
    smoke_mode = os.environ.get("PREPROC_ICM_SMOKE", "0").strip() == "1"

    cmd = [
        sys.executable,
        str(repo_dir / "scripts" / "run_preprocessing_icm_v4.py"),
        "--mode", "eval",
        "--eval_ckpt", str(eval_ckpt),
        "--out_dir", str(out_dir),
        "--cache_dir", str(cache_dir),
        "--auto_discover_datasets",
        "--search_roots", "/kaggle/input", str(cache_dir),
        "--auto_download_davis",
        "--auto_download_mots_gt",
        "--resume",
        "--datasets", *datasets,
        "--codecs", *codecs,
    ]
    if smoke_mode:
        cmd.extend(["--max_clips", "2", "--fast_complexity"])
    return cmd


def main() -> None:
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    try:
        import torch

        gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        print(f"[Bootstrap] PyTorch={torch.__version__}, CUDA={torch.cuda.is_available()}, Device={gpu_name}", flush=True)
    except Exception as exc:
        print(f"[Bootstrap] PyTorch probe warning: {exc}", flush=True)

    ensure_system_dependencies()
    repo_dir = prepare_repo(DEFAULT_WORK_REPO)
    patch_ffmpeg_stderr_quiet(repo_dir)

    out_dir = Path(os.environ.get("PREPROC_ICM_OUT_DIR", str(DEFAULT_OUT_DIR)))
    cache_dir = Path(os.environ.get("PREPROC_ICM_CACHE_DIR", str(DEFAULT_CACHE_DIR)))
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    eval_ckpt = stage_part1_resume_artifacts(out_dir)

    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_dir) + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    cmd = build_runner_command(repo_dir, out_dir, cache_dir, eval_ckpt)
    print("[Bootstrap] Launching Part 2 (InstSeg Eval + Full 7-Dataset Merge):", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=str(repo_dir), env=env, check=True)

    print("\n=== PreprocessingICM v4 Part 2 Output Artifacts ===", flush=True)
    for p in sorted(out_dir.rglob("*")):
        if p.is_file():
            print(f"  - {p.relative_to(out_dir)} ({p.stat().st_size:,} bytes)", flush=True)
    report_md = out_dir / "PREPROCESSING_ICM_V4_REPORT.md"
    if report_md.is_file():
        print("\n" + report_md.read_text(encoding="utf-8"), flush=True)


if __name__ == "__main__":
    main()
