from core import CoffeeSalesDataset
from analysis import summary,sales_by_dayofweek,sales_by_item,top_items,payment_method_ratio
from visualization import ChartBuilder,save_figure
import pandas as pd
from pathlib import Path
PATH = Path("data/dirty_cafe_sales.csv")
PATH_OUTPUT = Path("output/cleaned_cafe_sales.csv")
PATH_OUTPUT_CHARTS = Path("output/figures/chart.png")
def print_report(report: dict) -> None:
    """分层打印清洗报告：概览 → 列级明细 → 校验结果。"""
    print("\n" + "=" * 60)
    print("清洗概览")
    print("=" * 60)
    for key in ("source", "encoding", "raw_rows", "clean_rows",
                "deleted_rows", "duplicates_removed"):
        if key in report:
            print(f"  {key:<20}: {report[key]}")

    for section, title in (("columns", "列级明细"), ("validations", "校验结果")):
        data = report.get(section)
        if not data:
            continue
        print("\n" + "-" * 60)
        print(title)
        print("-" * 60)
        try:                       
            print(pd.DataFrame(data).T.to_string())
        except Exception:          
            for k, v in data.items():
                print(f"  {k}: {v}")
    print("=" * 60 + "\n")
def print_summary(cleaned: pd.DataFrame) ->None:
    print("\n" + "=" * 60)
    print("统计指标\n")
    print("=" * 60)
    ds=summary(cleaned)
    df = pd.DataFrame(ds,index=[0])
    print("\n" + "-" * 60)
    print(df)
    print("-" * 60)
    print("\n" + "=" * 60)
    print("统计方法\n")
    print("=" * 60)
    for title,func in ( ("品类销售额汇总",sales_by_item), ("按星期汇总",sales_by_dayofweek), ("支付方式占比",payment_method_ratio),("销售额 Top 5 品类",top_items)):
        print("\n" + "-" * 60)
        print(title)
        print("-" * 60)
        try:                       
            print(func(cleaned).T.to_string())
        except Exception as e:          
            print(f"{e}")
            continue
    print("=" * 60 + "\n")
def main():    
    while True:
        try:
            command = input("请输入命令：").strip()
            if command == "import":
                path = input("请输入文件路径，留空为默认：dirty_cafe_sale.csv:").strip()
                if path == "":
                    df = CoffeeSalesDataset.load(PATH)
                else:
                    df = CoffeeSalesDataset.load(path)
                print("已导入，注意：重复的有效操作仅保留最后一次")
                continue
            if command == "clean":
                if df is None:
                    print("请先导入")
                    continue
                cleaned, report = df.clean()
                print_report(report)
                print("已完成清洗")
                continue
            if command == "analysis":
                print_summary(cleaned)
                print("以上是统计指标和汇总方法")
                continue
            if command == "chart":
                figs= ChartBuilder(cleaned)
                for i in ("item_bar","trend_by_day","payment_pie"):
                    fig=figs.build(i)
                    save_figure(fig,PATH_OUTPUT_CHARTS)
                print(f"已输出图表，图表在output/figures文件夹中")
                continue
            else:
                print('请输入有效命令,可用命令: import , clean , analysis ,chart')
                continue
        except FileNotFoundError:
            print("请输入有效路径")
            continue
        except KeyboardInterrupt:
            print("\nBye!")
            break
        except Exception as e:
            print(f"未知错误{e}")



if __name__=="__main__":
    print("这是一个简单的数据清洗和统计分析工具包\n")
    print("你可以输入以下的命令来获取一些有用的结果\n")
    print("可用命令: import , clean , analysis ,chart")
    print("如想退出，直接按Ctrl-C。")
    main()