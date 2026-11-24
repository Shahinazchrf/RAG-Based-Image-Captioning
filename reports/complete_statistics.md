# Complete Dataset Statistics


## knowledge_base
- Records: **10000**
- Width: 150–640 px (mean 579.32)
- Height: 120–640 px (mean 483.32)
- Aspect ratio: 0.34–4.444 (mean 1.258)
- Caption words: total 524076, unique 9502
- Caption length: 6–46 (mean 10.48)
- YOLO: 53872 detections across 79 classes
- Objects/image: mean 5.39, max 44
- Confidence: 0.25–0.991 (mean 0.591)
- Coverage: objects 98.4%, attributes 52.6%, relationships 91.07%, context 100.0%
- Top classes: person (18463), car (2587), chair (2004), cup (1255), bottle (1191), dining table (1143), bowl (899), umbrella (765), sheep (751), cow (700)

## validation
- Records: **100**
- Width: 296–640 px (mean 597.73)
- Height: 291–640 px (mean 476.9)
- Aspect ratio: 0.65–2.0 (mean 1.306)
- Caption words: total 5278, unique 902
- Caption length: 7–39 (mean 10.56)
- YOLO: 547 detections across 69 classes
- Objects/image: mean 5.47, max 20
- Confidence: 0.252–0.954 (mean 0.603)
- Coverage: objects 99.0%, attributes 53.0%, relationships 93.0%, context 100.0%
- Top classes: person (171), car (27), cow (20), sheep (20), horse (15), bowl (15), cup (14), boat (14), chair (13), apple (12)

## test
- Records: **1000**
- Width: 256–640 px (mean 568.85)
- Height: 169–640 px (mean 485.52)
- Aspect ratio: 0.463–3.678 (mean 1.237)
- Caption words: total 52179, unique 3380
- Caption length: 7–39 (mean 10.43)
- YOLO: 5074 detections across 79 classes
- Objects/image: mean 5.07, max 35
- Confidence: 0.25–0.989 (mean 0.585)
- Coverage: objects 97.9%, attributes 49.3%, relationships 89.0%, context 100.0%
- Top classes: person (1784), car (301), chair (202), cup (133), bottle (110), dining table (108), bowl (85), kite (76), zebra (68), traffic light (67)

## Figures
- resolution: `reports/fig_resolution.png`
- aspect_ratio: `reports/fig_aspect_ratio.png`
- caption_words: `reports/fig_caption_words.png`
- yolo_confidence: `reports/fig_yolo_confidence.png`
- long_tail: `reports/fig_long_tail.png`
- attribute_coverage: `reports/fig_attribute_coverage.png`
- metadata_completeness: `reports/fig_metadata_completeness.png`