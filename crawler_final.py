"""
listing_page_crawler_raw.py
贝壳找房二手房列表页爬虫（原始信息版）
- 从列表页提取房源基础信息，并将 houseInfo 原始文本存入 house_info_raw 字段
- 户型、面积、朝向等后续由独立脚本解析
- 支持多城市选择、手动验证、可配置页数
"""

from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.chrome.options import Options
import time
import random
import pandas as pd
import re
import json
import os
from datetime import datetime

# ======================== 配置 ========================
CHROME_PATH = r'D:\chrome-win64\chrome.exe'  # 请修改为你的 Chromium 路径
MAX_PAGES = 4                                   # 每个城市爬取页数
OUTPUT_PREFIX = 'houses_raw'
CITIES = [
    {"name": "北京", "domain": "bj.ke.com"},
    {"name": "上海", "domain": "sh.ke.com"},
    {"name": "广州", "domain": "gz.ke.com"},
    {"name": "深圳", "domain": "sz.ke.com"},
    {"name": "成都", "domain": "cd.ke.com"},
    {"name": "杭州", "domain": "hz.ke.com"},
    {"name": "重庆", "domain": "cq.ke.com"},
    {"name": "武汉", "domain": "wh.ke.com"},
    {"name": "西安", "domain": "xa.ke.com"},
    {"name": "南京", "domain": "nj.ke.com"},
    {"name": "天津", "domain": "tj.ke.com"},
    {"name": "苏州", "domain": "su.ke.com"},
    {"name": "郑州", "domain": "zz.ke.com"},
    {"name": "长沙", "domain": "cs.ke.com"},
    {"name": "青岛", "domain": "qd.ke.com"},
]
# =====================================================

def init_driver():
    options = Options()
    if CHROME_PATH:
        options.binary_location = CHROME_PATH
    options.add_argument('--disable-blink-features=AutomationControlled')
    options.add_experimental_option("excludeSwitches", ["enable-automation"])
    options.add_experimental_option('useAutomationExtension', False)
    driver = webdriver.Chrome(options=options)
    return driver

def wait_for_manual_intervention(driver):
    if "登录" in driver.title or "passport" in driver.current_url:
        print("\n" + "="*50)
        print("检测到登录页面，请手动完成登录（手机号+验证码或账号密码）")
        print("登录成功后，在此按回车键继续...")
        input()
        print("继续爬取...")
        time.sleep(3)
    elif "CAPTCHA" in driver.title or "验证" in driver.page_source:
        print("\n" + "="*50)
        print("⚠️ 遇到验证页面，请手动完成验证")
        print("验证通过后，在此按回车键继续...")
        input()
        print("继续爬取...")
        time.sleep(3)

def parse_house_from_listing(li_element, city_name):
    house = {}

    # 标题
    try:
        title_elem = li_element.find_element(By.CSS_SELECTOR, '.title a')
        house['title'] = title_elem.text.strip()
        house['source_url'] = title_elem.get_attribute('href')
        house['house_code'] = house['source_url'].split('/')[-1].replace('.html', '')
    except:
        house['title'] = house['source_url'] = house['house_code'] = ''

    # 价格
    try:
        price_elem = li_element.find_element(By.CSS_SELECTOR, '.totalPrice span')
        price_text = price_elem.text.strip().replace('万', '')
        house['price'] = float(price_text) if price_text else None
    except:
        house['price'] = None

    # 单价
    try:
        unit_elem = li_element.find_element(By.CSS_SELECTOR, '.unitPrice span')
        unit_text = unit_elem.text.strip().replace('元/平米', '')
        house['price_per_m2'] = float(unit_text) if unit_text else None
    except:
        house['price_per_m2'] = None

    # ----- 原始 houseInfo 文本 -----
    try:
        info_elem = li_element.find_element(By.CSS_SELECTOR, '.houseInfo')
        house['house_info_raw'] = info_elem.text.strip()
    except:
        house['house_info_raw'] = ''

    # ----- 以下字段全部留空（后续解析）-----
    house['area'] = None
    house['bedrooms'] = None
    house['living_rooms'] = None
    house['bathrooms'] = None
    house['orientation'] = ''
    house['decoration'] = ''

    # 楼层信息（单独提取）
    try:
        floor_elem = li_element.find_element(By.CSS_SELECTOR, '.positionInfo')
        floor_text = floor_elem.text.strip()
        match_level = re.search(r'([低中高]楼层)', floor_text)
        house['floor_level'] = match_level.group(1) if match_level else ''
        match_total = re.search(r'共(\d+)层', floor_text)
        house['floor_total'] = int(match_total.group(1)) if match_total else None
    except:
        house['floor_level'] = ''
        house['floor_total'] = None

    # 建筑类型（简单提取）
    house['building_type'] = ''
    try:
        if '板楼' in floor_text:
            house['building_type'] = '板楼'
        elif '塔楼' in floor_text:
            house['building_type'] = '塔楼'
        elif '板塔结合' in floor_text:
            house['building_type'] = '板塔结合'
    except:
        pass

    # 区域
    try:
        position_elem = li_element.find_element(By.CSS_SELECTOR, '.positionInfo a')
        position_text = position_elem.text.strip()
        parts = position_text.split()
        house['district'] = parts[0] if len(parts) >= 1 else ''
        house['sub_district'] = parts[1] if len(parts) >= 2 else ''
    except:
        house['district'] = house['sub_district'] = ''

    # 关注人数
    try:
        follow_elem = li_element.find_element(By.CSS_SELECTOR, '.followInfo')
        follow_text = follow_elem.text.strip()
        match = re.search(r'(\d+)', follow_text)
        house['follow_count'] = int(match.group(1)) if match else 0
    except:
        house['follow_count'] = 0

    # 标签
    tags = []
    try:
        tag_elems = li_element.find_elements(By.CSS_SELECTOR, '.tag span')
        tags = [tag.text.strip() for tag in tag_elems]
    except:
        pass
    house['tags'] = ','.join(tags)

    # 图片（多张）
    try:
        img_elems = li_element.find_elements(By.CSS_SELECTOR, '.lj-lazy')
        img_urls = []
        for img in img_elems:
            src = img.get_attribute('data-original') or img.get_attribute('src')
            if src:
                img_urls.append(src)
        house['image_urls'] = json.dumps(img_urls, ensure_ascii=False)
    except:
        house['image_urls'] = '[]'

    # 固定字段
    house['city'] = city_name
    house['source'] = '贝壳找房列表页'
    house['listing_time'] = ''
    house['purpose'] = ''

    return house

def show_city_menu():
    print("\n可爬取的城市列表：")
    for i, city in enumerate(CITIES, 1):
        mark = '✓' if city.get('selected', False) else ' '
        print(f"   {i:2d}. [{mark}] {city['name']} ({city['domain']})")
    print("   0. 退出")

def main():
    driver = init_driver()
    print("浏览器已启动。")

    while True:
        show_city_menu()
        try:
            choice = int(input("\n请输入要爬取的城市序号（输入 0 退出）："))
        except ValueError:
            print("输入无效，请重新输入。")
            continue

        if choice == 0:
            break
        if choice < 1 or choice > len(CITIES):
            print("序号超出范围，请重新输入。")
            continue

        city = CITIES[choice-1]
        city_name = city['name']
        domain = city['domain']
        base_url = f"https://{domain}/ershoufang/"

        print(f"\n{'='*10} 开始爬取 {city_name} 列表页（原始信息版）{'='*10}")

        driver.get(base_url)
        time.sleep(5)
        wait_for_manual_intervention(driver)

        all_houses = []
        for page in range(1, MAX_PAGES + 1):
            if page == 1:
                url = base_url
            else:
                url = f"{base_url}pg{page}/"
            print(f"\n正在处理 {city_name} 第 {page} 页: {url}")
            driver.get(url)
            time.sleep(random.uniform(4, 7))

            wait_for_manual_intervention(driver)

            try:
                WebDriverWait(driver, 10).until(
                    EC.presence_of_element_located((By.CSS_SELECTOR, '.sellListContent li'))
                )
            except:
                print("列表页加载超时，可能被反爬，跳过此页")
                continue

            items = driver.find_elements(By.CSS_SELECTOR, '.sellListContent li')
            print(f"找到 {len(items)} 个房源")

            for idx, li in enumerate(items, 1):
                print(f"  [{idx}/{len(items)}] 解析...")
                try:
                    house = parse_house_from_listing(li, city_name)
                    if house.get('title'):
                        all_houses.append(house)
                        print(f"    成功: {house['title'][:20]}...")
                    else:
                        print("    解析失败（无标题）")
                except Exception as e:
                    print(f"    解析异常: {e}")
                time.sleep(random.uniform(1, 2))

        if all_houses:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"{OUTPUT_PREFIX}_{city_name}_p{MAX_PAGES}_{timestamp}.xlsx"
            df = pd.DataFrame(all_houses)
            df.to_excel(filename, index=False)
            print(f"\n✅ {city_name} 爬取完成，共 {len(all_houses)} 条房源，已保存到 {filename}")
        else:
            print(f"\n❌ {city_name} 没有爬取到任何房源。")

        city['selected'] = True

    driver.quit()
    print("程序结束。")

if __name__ == '__main__':
    main()