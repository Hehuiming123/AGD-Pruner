window.AGD_PROJECT = {
  "title": "AGD-Pruner: Action-Gradient-Distilled Visual Token Pruning for Vision-Language-Action Models",
  "name": "AGD-Pruner",
  "conference": "AAAI 2027",
  "acceptanceDate": "2026-12-01",
  "initialReleaseDate": "2026-07-26",
  "authors": [
    {
      "name": "Xing Lan",
      "affiliation": [1, 2, 3, 4],
      "corresponding": false
    },
    {
      "name": "Huiming He",
      "affiliation": [1, 2],
      "corresponding": false
    },
    {
      "name": "Weifan Guan",
      "affiliation": 2,
      "corresponding": false
    },
    {
      "name": "Feiliang Ren",
      "affiliation": 1,
      "corresponding": false
    },
    {
      "name": "Tong Ning",
      "affiliation": 5,
      "corresponding": false
    },
    {
      "name": "Yuanguo Bi",
      "affiliation": 1,
      "corresponding": false
    },
    {
      "name": "Peisong Wang",
      "affiliation": 2,
      "corresponding": false
    },
    {
      "name": "Qinghao Hu",
      "affiliation": [2, 6],
      "corresponding": true,
      "url": "https://ia.cas.cn/rcdw/fyjy/202404/t20240422_7129842.html"
    }
  ],
  "affiliations": {
    "1": "School of Computer Science and Engineering, Northeastern University",
    "2": "Institute of Automation, Chinese Academy of Sciences",
    "3": "State Key Lab. of Novel Software Technology, Nanjing University",
    "4": "Key Laboratory of Symbolic Computation and Knowledge Engineering of Ministry of Education, Jilin University",
    "5": "Nanjing University of Science and Technology",
    "6": "AiRiA"
  },
  "correspondingEmail": "huqinghao2014@ia.ac.cn",
  "libero": [
    {
      "method": "Unpruned",
      "backbone": "OpenVLA-OFT",
      "pruning": 0,
      "success": [
        92.2,
        98.6,
        96.6,
        93.0,
        95.1
      ],
      "flops": 3.973,
      "latency": 202.8,
      "speedup": 1.0
    },
    {
      "method": "Unpruned",
      "backbone": "pi0.5",
      "pruning": 0,
      "success": [
        98.6,
        98.4,
        98.8,
        93.6,
        97.4
      ],
      "flops": 2.115,
      "latency": 137.2,
      "speedup": 1.0
    },
    {
      "method": "FastV",
      "backbone": "OpenVLA-OFT",
      "pruning": 30,
      "success": [
        93.0,
        97.8,
        96.8,
        92.8,
        95.1
      ],
      "flops": 3.082,
      "latency": 184.4,
      "speedup": 1.1
    },
    {
      "method": "FastV",
      "backbone": "pi0.5",
      "pruning": 30,
      "success": [
        98.4,
        98.2,
        98.6,
        92.8,
        97.0
      ],
      "flops": 1.327,
      "latency": 128.4,
      "speedup": 1.07
    },
    {
      "method": "VLA-IAP",
      "backbone": "OpenVLA-OFT",
      "pruning": 30,
      "success": [
        92.8,
        97.6,
        96.0,
        94.2,
        95.2
      ],
      "flops": 2.958,
      "latency": 176.8,
      "speedup": 1.15
    },
    {
      "method": "VLA-IAP",
      "backbone": "pi0.5",
      "pruning": 30,
      "success": [
        98.4,
        98.6,
        98.2,
        95.2,
        97.6
      ],
      "flops": 1.234,
      "latency": 121.2,
      "speedup": 1.13
    },
    {
      "method": "VLA-ADP",
      "backbone": "OpenVLA-OFT",
      "pruning": 30,
      "success": [
        92.6,
        97.8,
        96.6,
        93.4,
        95.1
      ],
      "flops": 3.006,
      "latency": 181.2,
      "speedup": 1.12
    },
    {
      "method": "VLA-ADP",
      "backbone": "pi0.5",
      "pruning": 30,
      "success": [
        98.0,
        98.8,
        98.2,
        92.6,
        96.9
      ],
      "flops": 1.283,
      "latency": 125.7,
      "speedup": 1.1
    },
    {
      "method": "SpecPrune-VLA",
      "backbone": "OpenVLA-OFT",
      "pruning": 30,
      "success": [
        92.0,
        98.4,
        96.8,
        93.0,
        95.1
      ],
      "flops": 2.982,
      "latency": 179.1,
      "speedup": 1.13
    },
    {
      "method": "SpecPrune-VLA",
      "backbone": "pi0.5",
      "pruning": 30,
      "success": [
        98.2,
        98.0,
        98.4,
        93.0,
        96.9
      ],
      "flops": 1.256,
      "latency": 123.3,
      "speedup": 1.12
    },
    {
      "method": "VLA-Pruner",
      "backbone": "OpenVLA-OFT",
      "pruning": 30,
      "success": [
        92.8,
        98.2,
        96.8,
        94.4,
        95.6
      ],
      "flops": 3.184,
      "latency": 188.7,
      "speedup": 1.08
    },
    {
      "method": "VLA-Pruner",
      "backbone": "pi0.5",
      "pruning": 30,
      "success": [
        98.6,
        98.4,
        98.0,
        93.8,
        97.2
      ],
      "flops": 1.372,
      "latency": 132.5,
      "speedup": 1.04
    },
    {
      "method": "AGD-Pruner",
      "backbone": "OpenVLA-OFT",
      "pruning": 30,
      "success": [
        92.6,
        98.4,
        97.4,
        94.4,
        95.7
      ],
      "flops": 2.934,
      "latency": 171.9,
      "speedup": 1.18
    },
    {
      "method": "AGD-Pruner",
      "backbone": "pi0.5",
      "pruning": 30,
      "success": [
        99.0,
        99.2,
        98.2,
        93.4,
        97.5
      ],
      "flops": 1.203,
      "latency": 118.5,
      "speedup": 1.16
    },
    {
      "method": "FastV",
      "backbone": "OpenVLA-OFT",
      "pruning": 50,
      "success": [
        92.4,
        97.6,
        97.2,
        93.8,
        95.3
      ],
      "flops": 2.486,
      "latency": 166.3,
      "speedup": 1.22
    },
    {
      "method": "FastV",
      "backbone": "pi0.5",
      "pruning": 50,
      "success": [
        98.2,
        98.0,
        98.4,
        93.0,
        96.9
      ],
      "flops": 1.106,
      "latency": 123.2,
      "speedup": 1.11
    },
    {
      "method": "VLA-IAP",
      "backbone": "OpenVLA-OFT",
      "pruning": 50,
      "success": [
        90.8,
        97.2,
        97.0,
        94.0,
        94.8
      ],
      "flops": 2.286,
      "latency": 158.4,
      "speedup": 1.28
    },
    {
      "method": "VLA-IAP",
      "backbone": "pi0.5",
      "pruning": 50,
      "success": [
        97.4,
        96.8,
        96.8,
        93.6,
        96.2
      ],
      "flops": 1.003,
      "latency": 116.2,
      "speedup": 1.18
    },
    {
      "method": "VLA-ADP",
      "backbone": "OpenVLA-OFT",
      "pruning": 50,
      "success": [
        92.2,
        97.2,
        97.2,
        93.4,
        95.0
      ],
      "flops": 2.376,
      "latency": 164.3,
      "speedup": 1.23
    },
    {
      "method": "VLA-ADP",
      "backbone": "pi0.5",
      "pruning": 50,
      "success": [
        97.0,
        98.8,
        97.2,
        92.0,
        96.2
      ],
      "flops": 1.067,
      "latency": 120.4,
      "speedup": 1.14
    },
    {
      "method": "SpecPrune-VLA",
      "backbone": "OpenVLA-OFT",
      "pruning": 50,
      "success": [
        91.4,
        97.2,
        96.4,
        94.4,
        94.9
      ],
      "flops": 2.334,
      "latency": 161.7,
      "speedup": 1.26
    },
    {
      "method": "SpecPrune-VLA",
      "backbone": "pi0.5",
      "pruning": 50,
      "success": [
        97.2,
        97.0,
        96.6,
        93.2,
        96.0
      ],
      "flops": 1.032,
      "latency": 118.6,
      "speedup": 1.16
    },
    {
      "method": "VLA-Pruner",
      "backbone": "OpenVLA-OFT",
      "pruning": 50,
      "success": [
        92.0,
        97.2,
        97.2,
        93.2,
        94.9
      ],
      "flops": 2.573,
      "latency": 169.2,
      "speedup": 1.2
    },
    {
      "method": "VLA-Pruner",
      "backbone": "pi0.5",
      "pruning": 50,
      "success": [
        98.4,
        98.2,
        97.8,
        93.6,
        97.0
      ],
      "flops": 1.164,
      "latency": 126.4,
      "speedup": 1.09
    },
    {
      "method": "AGD-Pruner",
      "backbone": "OpenVLA-OFT",
      "pruning": 50,
      "success": [
        92.6,
        98.0,
        97.2,
        94.2,
        95.5
      ],
      "flops": 2.252,
      "latency": 154.8,
      "speedup": 1.31
    },
    {
      "method": "AGD-Pruner",
      "backbone": "pi0.5",
      "pruning": 50,
      "success": [
        98.6,
        98.2,
        97.4,
        93.4,
        96.9
      ],
      "flops": 0.979,
      "latency": 113.4,
      "speedup": 1.21
    },
    {
      "method": "FastV",
      "backbone": "OpenVLA-OFT",
      "pruning": 70,
      "success": [
        92.2,
        95.0,
        96.8,
        92.2,
        94.1
      ],
      "flops": 1.782,
      "latency": 143.8,
      "speedup": 1.41
    },
    {
      "method": "FastV",
      "backbone": "pi0.5",
      "pruning": 70,
      "success": [
        97.4,
        97.0,
        97.6,
        92.0,
        96.0
      ],
      "flops": 0.915,
      "latency": 116.1,
      "speedup": 1.18
    },
    {
      "method": "VLA-IAP",
      "backbone": "OpenVLA-OFT",
      "pruning": 70,
      "success": [
        91.6,
        93.4,
        95.0,
        94.6,
        93.7
      ],
      "flops": 1.628,
      "latency": 133.4,
      "speedup": 1.52
    },
    {
      "method": "VLA-IAP",
      "backbone": "pi0.5",
      "pruning": 70,
      "success": [
        96.2,
        95.6,
        92.2,
        90.2,
        93.5
      ],
      "flops": 0.794,
      "latency": 108.6,
      "speedup": 1.26
    },
    {
      "method": "VLA-ADP",
      "backbone": "OpenVLA-OFT",
      "pruning": 70,
      "success": [
        92.8,
        96.4,
        96.2,
        92.4,
        94.5
      ],
      "flops": 1.704,
      "latency": 139.7,
      "speedup": 1.45
    },
    {
      "method": "VLA-ADP",
      "backbone": "pi0.5",
      "pruning": 70,
      "success": [
        94.0,
        95.4,
        90.2,
        72.4,
        88.0
      ],
      "flops": 0.853,
      "latency": 112.8,
      "speedup": 1.22
    },
    {
      "method": "SpecPrune-VLA",
      "backbone": "OpenVLA-OFT",
      "pruning": 70,
      "success": [
        92.0,
        95.4,
        96.2,
        91.2,
        93.7
      ],
      "flops": 1.652,
      "latency": 136.2,
      "speedup": 1.49
    },
    {
      "method": "SpecPrune-VLA",
      "backbone": "pi0.5",
      "pruning": 70,
      "success": [
        95.0,
        93.6,
        92.4,
        90.2,
        92.8
      ],
      "flops": 0.826,
      "latency": 110.4,
      "speedup": 1.24
    },
    {
      "method": "VLA-Pruner",
      "backbone": "OpenVLA-OFT",
      "pruning": 70,
      "success": [
        91.6,
        96.0,
        96.8,
        91.8,
        94.1
      ],
      "flops": 1.847,
      "latency": 148.3,
      "speedup": 1.37
    },
    {
      "method": "VLA-Pruner",
      "backbone": "pi0.5",
      "pruning": 70,
      "success": [
        95.4,
        94.6,
        93.8,
        93.4,
        94.3
      ],
      "flops": 0.962,
      "latency": 119.4,
      "speedup": 1.15
    },
    {
      "method": "AGD-Pruner",
      "backbone": "OpenVLA-OFT",
      "pruning": 70,
      "success": [
        93.0,
        96.6,
        97.2,
        93.8,
        95.2
      ],
      "flops": 1.576,
      "latency": 130.4,
      "speedup": 1.56
    },
    {
      "method": "AGD-Pruner",
      "backbone": "pi0.5",
      "pruning": 70,
      "success": [
        97.8,
        97.8,
        97.2,
        91.8,
        96.2
      ],
      "flops": 0.758,
      "latency": 105.8,
      "speedup": 1.3
    },
    {
      "method": "FastV",
      "backbone": "OpenVLA-OFT",
      "pruning": 90,
      "success": [
        90.4,
        68.2,
        94.6,
        48.8,
        75.5
      ],
      "flops": 1.113,
      "latency": 128.4,
      "speedup": 1.58
    },
    {
      "method": "FastV",
      "backbone": "pi0.5",
      "pruning": 90,
      "success": [
        82.6,
        78.4,
        80.2,
        56.4,
        74.4
      ],
      "flops": 0.687,
      "latency": 108.2,
      "speedup": 1.27
    },
    {
      "method": "VLA-IAP",
      "backbone": "OpenVLA-OFT",
      "pruning": 90,
      "success": [
        90.8,
        70.4,
        92.2,
        53.0,
        76.6
      ],
      "flops": 0.946,
      "latency": 117.9,
      "speedup": 1.72
    },
    {
      "method": "VLA-IAP",
      "backbone": "pi0.5",
      "pruning": 90,
      "success": [
        62.4,
        60.8,
        61.2,
        58.6,
        60.8
      ],
      "flops": 0.563,
      "latency": 100.8,
      "speedup": 1.36
    },
    {
      "method": "VLA-ADP",
      "backbone": "OpenVLA-OFT",
      "pruning": 90,
      "success": [
        86.8,
        81.6,
        86.6,
        31.2,
        71.6
      ],
      "flops": 1.038,
      "latency": 124.4,
      "speedup": 1.63
    },
    {
      "method": "VLA-ADP",
      "backbone": "pi0.5",
      "pruning": 90,
      "success": [
        56.2,
        54.6,
        55.0,
        53.8,
        54.9
      ],
      "flops": 0.625,
      "latency": 104.8,
      "speedup": 1.31
    },
    {
      "method": "SpecPrune-VLA",
      "backbone": "OpenVLA-OFT",
      "pruning": 90,
      "success": [
        91.4,
        69.6,
        93.0,
        60.2,
        78.6
      ],
      "flops": 0.984,
      "latency": 120.7,
      "speedup": 1.68
    },
    {
      "method": "SpecPrune-VLA",
      "backbone": "pi0.5",
      "pruning": 90,
      "success": [
        61.0,
        59.4,
        60.2,
        59.0,
        59.9
      ],
      "flops": 0.592,
      "latency": 102.5,
      "speedup": 1.34
    },
    {
      "method": "VLA-Pruner",
      "backbone": "OpenVLA-OFT",
      "pruning": 90,
      "success": [
        90.6,
        46.8,
        95.6,
        65.8,
        74.7
      ],
      "flops": 1.185,
      "latency": 132.5,
      "speedup": 1.53
    },
    {
      "method": "VLA-Pruner",
      "backbone": "pi0.5",
      "pruning": 90,
      "success": [
        70.2,
        68.6,
        67.4,
        65.0,
        67.8
      ],
      "flops": 0.736,
      "latency": 111.7,
      "speedup": 1.24
    },
    {
      "method": "AGD-Pruner",
      "backbone": "OpenVLA-OFT",
      "pruning": 90,
      "success": [
        92.6,
        82.8,
        95.3,
        86.5,
        89.3
      ],
      "flops": 0.899,
      "latency": 114.6,
      "speedup": 1.77
    },
    {
      "method": "AGD-Pruner",
      "backbone": "pi0.5",
      "pruning": 90,
      "success": [
        84.4,
        80.0,
        76.6,
        61.8,
        75.7
      ],
      "flops": 0.535,
      "latency": 98.2,
      "speedup": 1.4
    }
  ],
  "simpler": [
    {
      "method": "CogACT",
      "protocol": "Visual Matching",
      "success": [
        95.7,
        97.0,
        61.6,
        42.6,
        74.2
      ],
      "flops": 1.864,
      "latency": 173.7,
      "speedup": 1.0
    },
    {
      "method": "FastV",
      "protocol": "Visual Matching",
      "success": [
        95.9,
        97.2,
        62.1,
        43.8,
        74.8
      ],
      "flops": 0.783,
      "latency": 152.3,
      "speedup": 1.14
    },
    {
      "method": "VLA-Cache",
      "protocol": "Visual Matching",
      "success": [
        96.0,
        97.4,
        62.5,
        43.6,
        74.9
      ],
      "flops": 1.527,
      "latency": 145.9,
      "speedup": 1.19
    },
    {
      "method": "AGD-Pruner",
      "protocol": "Visual Matching",
      "success": [
        89.7,
        99.0,
        65.7,
        71.3,
        81.4
      ],
      "flops": 0.694,
      "latency": 133.9,
      "speedup": 1.3
    },
    {
      "method": "CogACT",
      "protocol": "Variant Aggregation",
      "success": [
        90.1,
        74.5,
        28.3,
        46.6,
        59.9
      ],
      "flops": 1.825,
      "latency": 167.6,
      "speedup": 1.0
    },
    {
      "method": "FastV",
      "protocol": "Variant Aggregation",
      "success": [
        90.5,
        73.0,
        29.2,
        49.0,
        60.4
      ],
      "flops": 0.768,
      "latency": 148.9,
      "speedup": 1.13
    },
    {
      "method": "VLA-Cache",
      "protocol": "Variant Aggregation",
      "success": [
        90.8,
        73.8,
        30.0,
        48.6,
        60.8
      ],
      "flops": 1.514,
      "latency": 142.0,
      "speedup": 1.18
    },
    {
      "method": "AGD-Pruner",
      "protocol": "Variant Aggregation",
      "success": [
        89.3,
        71.3,
        37.8,
        53.4,
        63.0
      ],
      "flops": 0.679,
      "latency": 127.0,
      "speedup": 1.32
    }
  ],
  "realRobot": [
    {
      "method": "Unpruned",
      "successes": [
        26,
        27,
        26,
        26
      ],
      "latency": 444.6,
      "speedup": 1.0
    },
    {
      "method": "AGD-Pruner",
      "successes": [
        27,
        26,
        27,
        25
      ],
      "latency": 329.3,
      "speedup": 1.35
    }
  ],
  "modules": [
    {
      "method": "Ranker Top-K",
      "success": [
        95.5,
        95.3,
        94.8,
        88.8
      ],
      "selectorOverhead": 0.9
    },
    {
      "method": "+ View-adaptive",
      "success": [
        95.5,
        95.4,
        95.0,
        89.0
      ],
      "selectorOverhead": 1.1
    },
    {
      "method": "+ Spatial reduction",
      "success": [
        95.6,
        95.4,
        95.1,
        89.1
      ],
      "selectorOverhead": 2.9
    },
    {
      "method": "Full AGD-Pruner",
      "success": [
        95.7,
        95.5,
        95.2,
        89.3
      ],
      "selectorOverhead": 3.1
    }
  ],
  "abstract": "Vision-Language-Action (VLA) models map multimodal inputs to robot actions, yet multi-view observations and multimodal backbones incur high inference costs. Existing visual token pruning methods inherit VLM/LLM criteria and rank tokens by semantic relevance or attention saliency. These criteria can discard action-critical tokens and amplify closed-loop policy errors. We propose AGD-Pruner, formulating VLA pruning as decision-aligned visual token retention to preserve action decision consistency between pruned and unpruned policies under limited visual budgets. We propose an action-gradient sensitivity formulation based on first-order Taylor analysis, linking token perturbations to action-space objective changes and making action-loss gradients a practical proxy for token sensitivity. Based on this link, we propose Self-Action Sensitivity and Expert-Residual Sensitivity to measure sensitivity along the current policy action and policy-expert residual directions, respectively. Their fusion preserves policy responses, improves alignment with expert actions, and reduces action deviation under a fixed budget. Because online gradients are costly for real-time control, we propose an MLP-based token ranker that distills the fused sensitivity ordering. The ranker uses current policy input to predict a reusable prior for gradient-sensitivity ranking, enabling low-cost, gradient-free pruning. We also propose sensitivity-guided view-adaptive allocation and spatial redundancy reduction to preserve complementary multi-view evidence and help selected tokens cover action-related evidence across the scene. On LIBERO, AGD-Pruner shows notable success-rate gains over strong baselines on both OpenVLA-OFT and pi0.5, with 1.56x and 1.30x speedups. On SIMPLER, it gains 6.5% and 2.2% on Visual Matching and Variant Aggregation, with 1.30x and 1.32x speedups. Real-world Franka tests show about 1.35x acceleration with performance close to the unpruned policy."
};
