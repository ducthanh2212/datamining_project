import pandas as pd
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import fpgrowth, association_rules  # ← FP-GROWTH ở đây!

# 1. Chuẩn bị dữ liệu
dataset = [
    ['Sữa', 'Hành tây', 'Hạt nhục đậu khấu', 'Đậu kídney', 'Trứng', 'Sữa chua'],
    ['Cà chua', 'Hành tây', 'Hạt nhục đậu khấu', 'Đậu kídney', 'Trứng', 'Sữa chua'],
    ['Sữa', 'Táo', 'Đậu kídney', 'Trứng'],
    ['Sữa', 'Hành tây', 'Ngô', 'Đậu kídney', 'Sữa chua'],
    ['Ngô', 'Hành tây', 'Đậu kídney', 'Kem', 'Trứng']
]

# 2. Mã hóa dữ liệu (One-Hot Encoding)
te = TransactionEncoder()
te_ary = te.fit(dataset).transform(dataset)
df = pd.DataFrame(te_ary, columns=te.columns_)

# 3. ⚡ ÁP DỤNG THUẬT TOÁN FP-GROWTH ⚡
frequent_itemsets = fpgrowth(df, min_support=0.6, use_colnames=True)


# 4. Tạo Luật kết hợp (giống Apriori)
rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=0.7)

# 5. Hiển thị kết quả
print("=" * 80)
print("THUẬT TOÁN: FP-GROWTH")  # ← Đây là FP-Growth!
print("=" * 80)

print("\n✅ Các tập phổ biến tìm được:")
print(frequent_itemsets)

print("\n🎯 Các luật kết hợp:")
print(rules[['antecedents', 'consequents', 'support', 'confidence', 'lift']])