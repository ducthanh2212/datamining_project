import pandas as pd
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import fpgrowth, association_rules
import matplotlib.pyplot as plt
import os

plt.rcParams['font.sans-serif'] = ['Arial']

def main():
    print("=" * 80)
    print("THUẬT TOÁN FP-GROWTH - PHÂN TÍCH GIỎ HÀNG")
    print("=" * 80)
    
    # 1. Dữ liệu mẫu (giống Apriori để dễ so sánh)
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
    te_ary = te.fit(dataset).transform(dataset)
    df = pd.DataFrame(te_ary, columns=te.columns_)
    
    print("\n📋 Dữ liệu sau mã hóa:")
    print(df)
    
    # 3. Tìm tập phổ biến với FP-Growth
    print("\n⚙️  Đang chạy FP-Growth (min_support = 0.6)...")
    frequent_itemsets = fpgrowth(df, min_support=0.6, use_colnames=True)
    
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
        print("⚠️  Không tìm thấy luật nào!")
    
    # 5. Vẽ biểu đồ (lưu vào thư mục khác để phân biệt)
    print("\n📊 Đang tạo biểu đồ...")
    os.makedirs('output/charts/fpgrowth', exist_ok=True)
    
    plt.figure(figsize=(12, 6))
    itemsets_str = frequent_itemsets['itemsets'].apply(lambda x: ', '.join(list(x)))
    plt.barh(itemsets_str, frequent_itemsets['support'], color='coral')
    plt.xlabel('Support', fontsize=12)
    plt.title('FP-Growth: Các tập phổ biến', fontsize=14)
    plt.tight_layout()
    plt.savefig('output/charts/fpgrowth/frequent_itemsets.png', dpi=300)
    print("  ✓ Đã lưu: output/charts/fpgrowth/frequent_itemsets.png")
    plt.close()
    
    if len(rules) > 0:
        plt.figure(figsize=(10, 8))
        plt.scatter(rules['support'], rules['confidence'], 
                   s=rules['lift']*100, alpha=0.6, color='coral')
        plt.xlabel('Support')
        plt.ylabel('Confidence')
        plt.title('FP-Growth: Association Rules')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('output/charts/fpgrowth/rules_scatter.png', dpi=300)
        print("  ✓ Đã lưu: output/charts/fpgrowth/rules_scatter.png")
        plt.close()
    
    # 6. Export CSV
    print("\n💾 Đang xuất CSV...")
    os.makedirs('output/reports/fpgrowth', exist_ok=True)
    
    itemsets_export = frequent_itemsets.copy()
    itemsets_export['itemsets'] = itemsets_export['itemsets'].apply(lambda x: ', '.join(list(x)))
    itemsets_export.to_csv('output/reports/fpgrowth/frequent_itemsets.csv', 
                          index=False, encoding='utf-8-sig')
    print("  ✓ Đã xuất: output/reports/fpgrowth/frequent_itemsets.csv")
    
    if len(rules) > 0:
        rules_export = rules.copy()
        rules_export['antecedents'] = rules_export['antecedents'].apply(lambda x: ', '.join(list(x)))
        rules_export['consequents'] = rules_export['consequents'].apply(lambda x: ', '.join(list(x)))
        rules_export.to_csv('output/reports/fpgrowth/association_rules.csv', 
                           index=False, encoding='utf-8-sig')
        print("  ✓ Đã xuất: output/reports/fpgrowth/association_rules.csv")
    
    print("\n" + "=" * 80)
    print("✅ HOÀN TẤT!")
    print("=" * 80)

if __name__ == "__main__":
    main()