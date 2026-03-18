"""
generate_users.py
生成模拟用户，包含有区域偏好和无偏好的用户。
"""

import pymysql
import random
import json
from datetime import datetime, timedelta

# 配置
MYSQL_HOST = 'localhost'
MYSQL_PORT = 3306
MYSQL_USER = 'root'
MYSQL_PASSWORD = ''
MYSQL_DATABASE = 'house_rec'

# 城市及区域（从 house 表统计得到，这里简化）
CITIES = ['北京', '上海', '广州', '深圳', '成都', '杭州', '重庆', '武汉', '西安', '南京', '天津', '苏州', '郑州', '长沙', '青岛']
DISTRICTS = {
    '北京': ['东城区', '西城区', '朝阳区', '海淀区', '丰台区'],
    '上海': ['黄浦区', '徐汇区', '长宁区', '静安区', '普陀区'],
    '广州': ['越秀区', '海珠区', '荔湾区', '天河区', '白云区'],
    '深圳': ['罗湖区', '福田区', '南山区', '宝安区', '龙岗区'],
    '成都': ['锦江区', '青羊区', '金牛区', '武侯区', '成华区'],
    '杭州': ['上城区', '下城区', '江干区', '拱墅区', '西湖区'],
    '重庆': ['渝中区', '江北区', '南岸区', '九龙坡区', '沙坪坝区'],
    '武汉': ['江岸区', '江汉区', '硚口区', '汉阳区', '武昌区'],
    '西安': ['新城区', '碑林区', '莲湖区', '灞桥区', '未央区'],
    '南京': ['玄武区', '秦淮区', '建邺区', '鼓楼区', '浦口区'],
    '天津': ['和平区', '河东区', '河西区', '南开区', '河北区'],
    '苏州': ['姑苏区', '虎丘区', '吴中区', '相城区', '吴江区'],
    '郑州': ['中原区', '二七区', '管城区', '金水区', '惠济区'],
    '长沙': ['芙蓉区', '天心区', '岳麓区', '开福区', '雨花区'],
    '青岛': ['市南区', '市北区', '黄岛区', '崂山区', '李沧区']
}

def generate_users(num_users=500):
    conn = pymysql.connect(host=MYSQL_HOST, port=MYSQL_PORT, user=MYSQL_USER, password=MYSQL_PASSWORD, database=MYSQL_DATABASE, charset='utf8mb4')
    cursor = conn.cursor()

    for i in range(1, num_users+1):
        username = f'user_{i:03d}'
        password = 'password123'
        role = random.choice(['buyer', 'renter'])
        email = f'{username}@example.com'
        phone = f'138{random.randint(10000000, 99999999)}'
        register_time = datetime.now() - timedelta(days=random.randint(1, 365))

        # 随机决定用户是否有地域偏好（70% 有，30% 无）
        has_preference = random.random() < 0.7

        if has_preference:
            # 有偏好的用户：选择特定城市，并可能选择该城市内的若干区域
            preferred_city = random.choice(CITIES)
            # 可能偏好整个城市，也可能偏好具体区域（80% 选择区域）
            if random.random() < 0.8:
                preferred_districts = random.sample(DISTRICTS.get(preferred_city, []), k=random.randint(1, 3))
            else:
                preferred_districts = []
            min_price = random.choice([50, 100, 150, 200, 300]) * 10000
            max_price = min_price + random.choice([50, 100, 200]) * 10000
            min_bedrooms = random.randint(1, 3)
            preference = {
                'city': preferred_city,
                'districts': preferred_districts,
                'min_price': min_price,
                'max_price': max_price,
                'min_bedrooms': min_bedrooms
            }
        else:
            # 无偏好的用户：preference 置空，表示对城市、区域无特定要求
            preference = {}

        preference_json = json.dumps(preference, ensure_ascii=False)

        sql = """
        INSERT INTO user (username, password, role, email, phone, register_time, preference)
        VALUES (%s, %s, %s, %s, %s, %s, %s)
        """
        cursor.execute(sql, (username, password, role, email, phone, register_time, preference_json))

    conn.commit()
    cursor.close()
    conn.close()
    print(f"成功插入 {num_users} 个用户（包含有/无偏好）")

if __name__ == '__main__':
    generate_users(1000)