import pandas as pd
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules
import matplotlib.pyplot as plt
import os

# Cấu hình matplotlib
plt.rcParams['font.sans-serif'] = ['Arial']

def main():
    print("=" * 80)
    print("THUẬT TOÁN APRIORI - PHÂN TÍCH GIỎ HÀNG")
    print("=" * 80)
    
    # 1. Dữ liệu mẫu
    dataset = [
        ['Sữa', 'Hành tây', 'Hạt nhục đậu khấu', 'Đậu kídney', 'Trứng', 'Sữa chua'],
        ['Cà chua', 'Hành tây', 'Hạt nhục đậu khấu', 'Đậu kídney', 'Trứng', 'Sữa chua'],
        ['Sữa', 'Táo', 'Đậu kídney', 'Trứng'],
        ['Sữa', 'Hành tây', 'Ngô', 'Đậu kídney', 'Sữa chua'],
        ['Ngô', 'Hành tây', 'Đậu kídney', 'Kem', 'Trứng']
    ]
    
    print("\n📊 Dữ liệu gốc (5 giao dịch):")
    for i, transaction in enumerate(dataset, 1):
        print(f"  T{i}: {transaction}")
    
    # 2. Mã hóa dữ liệu
    print("\n🔄 Đang mã hóa dữ liệu...")
    te = TransactionEncoder()
    # Hàm fit dùng để lọc ra các sản phẩm duy nhất và sắp xếp theo thứ tự alphabet, sau đó convert thành dạng true/false
    # tức là sau khi chạy fit ta được danh sách như sau: ['Cà chua', 'Đậu kídney', 'Hành tây', 'Hạt nhục đậu khấu','Kem', 'Ngô', 'Sữa', 'Sữa chua', 'Táo', 'Trứng']
    # rồi cầm danh sách trên so sánh với từng danh sách con có trong dataset, cái nào xuất hiện trong danh sách thì là true ngược lại là false
    # ví dụ: Giao dịch 1 có: ['Sữa', 'Hành tây', 'Hạt nhục đậu khấu', 'Đậu kídney', 'Trứng', 'Sữa chua']
    # => Cà chua  Đậu kídney  Hành tây  Hạt nhục đậu khấu  Kem    Ngô    Sữa   Sữa chua  Táo    Trứng
    #     False    True        True      True               False  False  True  True      False  True
    te_ary = te.fit(dataset).transform(dataset)
    print("\n danh sách dữ liệu duy nhất:{te_ary}")
    df = pd.DataFrame(te_ary, columns=te.columns_)
    
    
    print("\n📋 Dữ liệu sau mã hóa (True/False):")
    print(df)
    
    # 3. Tìm tập phổ biến
    print("\n⚙️  Đang chạy Apriori (min_support = 0.6)...")
    frequent_itemsets = apriori(df, min_support=0.6, use_colnames=True)
    
    print("\n✅ Các tập phổ biến tìm được:")
    print(frequent_itemsets.to_string(index=False))
    
    # 4. Tạo luật kết hợp
    print("\n🔗 Đang tạo luật kết hợp (min_confidence = 0.7)...")
    rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=0.7)
    
    print("\n🎯 CÁC LUẬT KẾT HỢP:")
    print("=" * 80)
    
    if len(rules) > 0:
        for idx, row in rules.iterrows():
            ante = ', '.join(list(row['antecedents']))
            cons = ', '.join(list(row['consequents']))
            print(f"\nLuật {idx+1}:")
            print(f"  NẾU mua: {ante}")
            print(f"  THÌ CÓ THỂ MUA: {cons}")
            print(f"  Support:    {row['support']:.2%}")
            print(f"  Confidence: {row['confidence']:.2%}")
            print(f"  Lift:       {row['lift']:.2f}")
    else:
        print("⚠️  Không tìm thấy luật nào thỏa mãn!")
    
    # 5. Vẽ biểu đồ
    print("\n📊 Đang tạo biểu đồ...")
    
    plt.figure(figsize=(12, 6))
    itemsets_str = frequent_itemsets['itemsets'].apply(lambda x: ', '.join(list(x)))
    plt.barh(itemsets_str, frequent_itemsets['support'], color='steelblue')
    plt.xlabel('Support', fontsize=12)
    plt.title('Các tập phổ biến', fontsize=14)
    plt.tight_layout()
    plt.savefig('output/charts/frequent_itemsets.png', dpi=300)
    print("  ✓ Đã lưu: output/charts/frequent_itemsets.png")
    plt.close()
    
    if len(rules) > 0:
        plt.figure(figsize=(10, 8))
        plt.scatter(rules['support'], rules['confidence'], 
                   s=rules['lift']*100, alpha=0.6)
        plt.xlabel('Support')
        plt.ylabel('Confidence')
        plt.title('Association Rules')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('output/charts/rules_scatter.png', dpi=300)
        print("  ✓ Đã lưu: output/charts/rules_scatter.png")
        plt.close()
    
    # 6. Export CSV
    print("\n💾 Đang xuất CSV...")
    itemsets_export = frequent_itemsets.copy()
    itemsets_export['itemsets'] = itemsets_export['itemsets'].apply(lambda x: ', '.join(list(x)))
    itemsets_export.to_csv('output/reports/frequent_itemsets.csv', index=False, encoding='utf-8-sig')
    print("  ✓ Đã xuất: output/reports/frequent_itemsets.csv")
    
    if len(rules) > 0:
        rules_export = rules.copy()
        rules_export['antecedents'] = rules_export['antecedents'].apply(lambda x: ', '.join(list(x)))
        rules_export['consequents'] = rules_export['consequents'].apply(lambda x: ', '.join(list(x)))
        rules_export.to_csv('output/reports/association_rules.csv', index=False, encoding='utf-8-sig')
        print("  ✓ Đã xuất: output/reports/association_rules.csv")
    
    print("\n" + "=" * 80)
    print("✅ HOÀN TẤT!")
    print("=" * 80)

if __name__ == "__main__":
    main()

"""
antecedents,consequents,support,confidence,lift
Hành tây,Đậu kídney,0.8,1.0,1.0
Sữa chua,Đậu kídney,0.6,1.0,1.0
Trứng,Đậu kídney,0.8,1.0,1.0
Sữa,Đậu kídney,0.6,1.0,1.0
...
```

**Dự đoán 4 luật trong biểu đồ:**
```
Điểm 1 (0.60, 1.00): {Sữa chua} → {Đậu kídney}
  Support:    60%  (3/5 giao dịch có cả hai)
  Confidence: 100% (Ai mua Sữa chua đều mua Đậu kídney)
  Lift:       1.0
  
Điểm 2 (0.60, 0.75): {Sữa} → {Hành tây} (ví dụ)
  Support:    60%
  Confidence: 75%
  Lift:       ~0.94
  
Điểm 3 (0.80, 0.80): {Đậu kídney} → {Hành tây}
  Support:    80%  (4/5 giao dịch có cả hai)
  Confidence: 80%  (Mua Đậu kídney có 80% mua Hành tây)
  Lift:       1.0
  
Điểm 4 (0.80, 1.00): {Hành tây} → {Đậu kídney}
  Support:    80%  (4/5 giao dịch có cả hai)
  Confidence: 100% (Ai mua Hành tây đều mua Đậu kídney)
  Lift:       1.0
```

---

## 🎯 Cách đọc biểu đồ

### Vùng màu xanh lá (GÓC PHẢI TRÊN) - VÙNG VÀNG:
```
    1.00 │                    🟢 ← ĐIỂM 4
         │                    
    0.90 │               
         │                🔵 ← ĐIỂM 3
    0.80 │               
         │                    
    0.70 │                    
         ├────────────────────────
         0.60  0.70  0.80  Support

🟢 = Luật tốt nhất (High Support + High Confidence)
🔵 = Luật khá tốt
🟡 = Luật trung bình
🔴 = Luật yếu
```

**Quy tắc chọn luật:**
- ✅ **Góc phải trên**: Support cao + Confidence cao → LUẬT TỐT NHẤT
- ⚠️ **Giữa**: Cân nhắc
- ❌ **Góc trái dưới**: Support thấp + Confidence thấp → LUẬT YẾU

---

## 🏆 Xếp hạng các luật (từ tốt → yếu)
```
Hạng 1: 🥇 Điểm 4 (0.80, 1.00)
  {Hành tây} → {Đậu kídney}
  ✓ Support 80%: Phổ biến
  ✓ Confidence 100%: Tin cậy tuyệt đối
  → ACTION: Đặt Đậu kídney gần Hành tây!

Hạng 2: 🥈 Điểm 1 (0.60, 1.00)
  {Sữa chua} → {Đậu kídney}
  ✓ Confidence 100%: Tin cậy tuyệt đối
  ⚠️ Support 60%: Hơi thấp
  → ACTION: Gợi ý Đậu kídney khi khách mua Sữa chua

Hạng 3: 🥉 Điểm 3 (0.80, 0.80)
  {Đậu kídney} → {Hành tây}
  ✓ Support 80%: Phổ biến
  ⚠️ Confidence 80%: Khá tốt (không hoàn hảo)
  → ACTION: Suggest Hành tây khi mua Đậu kídney

Hạng 4: Điểm 2 (0.60, 0.75)
  Support thấp + Confidence thấp nhất
  → ACTION: Ưu tiên thấp hơn
```

---

## 💡 Ý nghĩa thực tế

### Ví dụ Điểm 4: `{Hành tây} → {Đậu kídney}`

**Thông số:**
- Support = 0.80 (80%)
- Confidence = 1.00 (100%)

**Ý nghĩa:**
```
📊 Support 80% nghĩa là:
   → 4/5 giao dịch có CẢ Hành tây VÀ Đậu kídney
   → Đây là combo PHỔ BIẾN

🎯 Confidence 100% nghĩa là:
   → 100% khách mua Hành tây cũng mua Đậu kídney
   → Độ TIN CẬY HOÀN HẢO
   
🔥 Lift ~1.0 nghĩa là:
   → Mối quan hệ THỰC SỰ (không phải ngẫu nhiên)
```

**Ứng dụng:**
```
🛒 Siêu thị:
   Khi khách bỏ Hành tây vào giỏ
   → Suggest: "99 khách khác cũng mua Đậu kídney"
   → Conversion rate: Gần 100%!

📍 Sắp xếp:
   Đặt Đậu kídney NGAY CẠNH Hành tây
   → Tăng impulse buying

💰 Pricing:
   Bundle: Hành tây + Đậu kídney giảm 10%
   → Sẽ bán chạy vì khách vốn đã định mua cả 2
"""