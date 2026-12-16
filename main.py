from core import Dataset
from analysis import features,stats
from visualization import charts
import pandas as pd
from pathlib import Path
import os
def main():    
    while True:
        command = input("请输入命令：").strip()
        try:
            if command == "import":
                path = input("请输入文件路径，留空为默认：dirty_cafe_sale.csv:").strip()
                if path == "":
                    df = Dataset.data()
                    print(df)
                else:
                    df = Dataset.data()
                    print(Dataset.data(path))
                print("已导入，注意：重复的有效操作仅保留最后一次")
                continue
            if command == "clean":
                df = Dataset.clean()
                continue
            if command == "analysis":
                print("未接入功能，请稍后")
                continue
            if command == "chart":
                print("未接入功能，请稍后")
                continue
            else:
                print('请输入有效命令,可用命令: import , clean , analysis ,chart')
                continue
        except FileNotFoundError:
            print("请输入有效路径")
            continue



if __name__=="__main__":
    print("这是一个简单的数据清洗和统计分析工具包\n")
    print("你可以输入以下的命令来获取一些有用的结果\n")
    print("可用命令: import , clean , analysis ,chart")
    main()