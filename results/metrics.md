# Test split results (500 images, IoU > 0.33)

### OpenCV baseline {'min_area': 20, 'pad': 8, 'margin': 16, 'open_k': 5}

| class | precision | recall | F1 |
|---|---|---|---|
| open | 0.619 | 0.754 | 0.680 |
| short | 0.904 | 0.849 | 0.876 |
| mousebite | 0.522 | 0.410 | 0.459 |
| spur | 0.623 | 0.888 | 0.732 |
| copper | 0.812 | 0.961 | 0.881 |
| pin-hole | 0.987 | 0.643 | 0.778 |
| all | 0.713 | 0.739 | 0.725 |

Class-agnostic (defect found, any type): P=0.799 R=0.829 F1=0.814
Speed: 15.1 ms/image

### YOLOv8n (conf=0.25)

| class | precision | recall | F1 |
|---|---|---|---|
| open | 0.926 | 0.986 | 0.955 |
| short | 0.804 | 0.925 | 0.860 |
| mousebite | 0.899 | 0.976 | 0.936 |
| spur | 0.935 | 0.961 | 0.948 |
| copper | 0.908 | 0.983 | 0.944 |
| pin-hole | 0.846 | 0.981 | 0.908 |
| all | 0.887 | 0.970 | 0.927 |

Class-agnostic (defect found, any type): P=0.894 R=0.977 F1=0.933
Speed: 33.4 ms/image
