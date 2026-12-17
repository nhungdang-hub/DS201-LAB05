# DS201 Lab 05

Bài thực hành xây dựng và huấn luyện các mô hình Transformer cho ba bài toán NLP tiếng Việt:

- **UIT-ViOCD**: phân loại văn bản.
- **PhoNER**: nhận dạng thực thể (sequence labeling).
- **PhoMT**: dịch máy Anh → Việt.

## Cấu trúc

- `main/source/`: mã nguồn, module mô hình, tiện ích dữ liệu và tests.
- `main/{viocd,phoner,phomt}/`: checkpoint, vocabulary, metrics và lịch sử huấn luyện.
- `data-summary.json`: thống kê số lượng mẫu và batch shape.
- `smoke.json`: kết quả smoke test.

## Cài đặt và chạy

```bash
cd main/source
pip install -r requirements.txt
python assignment-1.py   # UIT-ViOCD
python assignment-2.py   # PhoNER
python assignment-3.py   # PhoMT
```

Chạy tests:

```bash
cd main/source
python -m pytest
```

Các script tự động sử dụng GPU CUDA nếu khả dụng, nếu không sẽ chạy trên CPU.
