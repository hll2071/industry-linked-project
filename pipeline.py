#!/usr/bin/env python
# coding: utf-8

# In[1]:


import os

os.environ['GOOGLE_API_KEY'] = 'AIzaSyCLI1iXiVVr3Leyu4TlBob3oEJqNTRmNUU'

import requests
import json
import time
import re
import spacy
import random
import threading
import pandas as pd
import google.generativeai as genai
from bs4 import BeautifulSoup
from functools import lru_cache
from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

genai.configure(api_key=os.environ['GOOGLE_API_KEY'])
model = genai.GenerativeModel('gemini-2.5-flash')

nlp = spacy.load("en_core_web_sm")

profanity_df = pd.read_csv('English.csv', header=None)
profanity_words = profanity_df[0].tolist()

headers = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/73.0.3683.86 Safari/537.36'
}

BASE_URL = "https://www.gsmarena.com"


# In[2]:


# 키워드
feature_keywords = {
    'Display': [
        # 디스플레이 기술
        'brightness', 'resolution', 'AMOLED', 'OLED', 'LCD', 'LTPO', 'IPS',
        'Super AMOLED', 'Dynamic AMOLED', 'Retina', 'ProMotion',
        'HDR', 'HDR10', 'HDR10+', 'High Dynamic Range', 'Dolby Vision',

        # 화면 사양
        'refresh rate', 'hz', 'hertz',
        'screen size', 'inch', 'inches', 'diagonal',
        '1080p', '2K', '4K', 'QHD', 'FHD', 'Full HD', 'Ultra HD', 'UHD',
        'PPI', 'pixels per inch', 'pixel density',
        'aspect ratio', '16:9', '18:9', '19:9', '20:9', '21:9',

        # 화면 디자인
        'bezels', 'bezel', 'notch', 'punch hole', 'hole punch',
        'under display', 'infinity display',

        # 화면 특징
        'sunlight visibility', 'outdoor visibility', 'Vision Booster',
        'touch response', 'touch sampling rate', 'color accuracy', 'color gamut',
        'always on display', 'AOD', 'blue light filter',

        # 기본 단어
        'screen', 'screens', 'display', 'displays', 'panel'
    ],

    'Design': [
        # 디자인 특징
        'design', 'frame', 'color', 'compact', 'slim', 'lightweight', 'premium',
        'size', 'small', 'large', 'big', 'phone size',
        'ergonomic', 'build quality', 'finish', 'matte', 'glossy',

        # 재질
        'metal', 'aluminum', 'glass', 'plastic', 'polycarbonate',
        'stainless steel', 'titanium', 'ceramic', 'vegan leather', 'leather',

        # 형태
        'thickness', 'thin', 'weight', 'grip', 'edges', 'curved', 'flat',
        'foldable', 'flip', 'fold', 'hinge'
    ],

    'Camera': [
        # 카메라 기술
        'OIS', 'Optical Image Stabilization',
        'EIS', 'Electronic Image Stabilization',
        'PDAF', 'Phase Detection Autofocus',
        'Laser AF', 'Laser Autofocus',
        'TOF', 'Time of Flight',

        # 카메라 종류
        'Camera Spec', 'Main Camera', 'Primary Camera', 'Front Camera', 'Selfie Camera',
        'Ultra Wide', 'ultra wide camera', 'wide angle', 'wide-angle',
        'Telephoto', 'telephoto camera', 'periscope', 'periscope camera',
        'Macro Camera', 'macro', 'Depth Sensor', 'depth camera',

        # 카메라 기능
        'Nightography', 'night mode', 'night sight', 'low light',
        'Portrait', 'portrait mode', 'bokeh',
        'HDR', 'Smart HDR',
        'zoom', 'optical zoom', 'digital zoom', '2x', '3x', '5x', '10x', '100x', 'Space Zoom',
        'video recording', '4K video', '8K video', '1080p video',
        'slow motion', 'slow-mo', 'time lapse', 'timelapse', 'hyperlapse',
        'stabilization', 'gimbal', 'Super Steady',

        # 센서 사양
        'MP', 'Megapixel', 'megapixels',
        'sensor', 'sensor size', 'ISOCELL', 'IMX', 'Sony sensor',
        'aperture', 'f/1.8', 'f/2.0', 'f/2.2',

        # 카메라 특징
        'filter', 'filters', 'AI camera', 'scene detection',
        'Pro mode', 'manual mode', 'RAW',

        # 기본 단어
        'camera', 'cameras', 'photo', 'photos', 'picture', 'pictures',
        'image', 'images', 'imaging', 'image processing', 'shot', 'shots',
        'photography', 'videography',

        # 객관적 특징
        'camera quality', 'image quality', 'photo quality', 'video quality'
    ],

    'Performance': [
        # 프로세서
        'AP', 'Application Processor', 'Processor', 'Chipset', 'SoC', 'System on Chip',
        'Snapdragon', 'SD', 'MediaTek', 'Dimensity', 'Exynos', 'Tensor', 'Apple Silicon',
        'A17', 'A18', 'Bionic',

        # 프로세서 구성요소
        'CPU', 'Central Processing Unit',
        'GPU', 'Graphics Processing Unit', 'Adreno', 'Mali',
        'NPU', 'Neural Processing Unit', 'AI Engine',

        # 메모리
        'RAM', 'Random Access Memory', 'memory',
        'LPDDR4', 'LPDDR5', 'LPDDR5X',
        'gigabytes', 'GB',

        # 성능 관련
        'performance', 'speed', 'processing power',
        'lag', 'laggy', 'stutter', 'stuttering', 'smooth', 'fluid',
        'gaming', 'gaming performance', 'FPS', 'frames per second',
        'benchmark', 'AnTuTu', 'Geekbench',
        'throttling', 'thermal', 'heating', 'heat management', 'cooling',

        # AI 관련
        'artificial intelligence', 'AI', 'machine learning', 'ML',
        'bloat', 'bloatware'
    ],

    'Battery': [
        # 배터리 용량
        'battery life', 'battery capacity', 'battery size',
        'mAh', 'milliampere-hour', 'milliampere hour', 'milliampere hours',
        'milliampere',
        'Wh', 'watt-hour', 'watt hour',

        # 충전 기술
        'charging speed', 'fast charging', 'quick charge', 'Quick Charge', 'QC',
        'wired charging', 'wireless charging', 'Qi charging', 'MagSafe',
        'reverse charging', 'reverse wireless charging', 'power share',
        'Super Fast Charging', 'VOOC', 'Dash Charge', 'Warp Charge', 'Flash Charge',
        'PD', 'Power Delivery', 'USB PD',

        # 충전 속도
        'watt', 'watt charging', 'watt charger', 'W',

        # 배터리 관련
        'charger', 'charging cable', 'charging brick', 'adapter',
        'hour battery', 'hours battery',

        # 사용 시간
        'screen time', 'screen-on time', 'SOT', 'hours screen',
        'video playback', 'standby time', 'talk time',
        'efficiency', 'power efficiency', 'battery optimization',

        # 기본 단어
        'battery', 'batteries', 'charge', 'charging'
    ],

    'Operating System (Software)': [
        # OS 종류
        'OS', 'Operating System',
        'Android', 'iOS', 'iPadOS',

        # 안드로이드 버전
        'Android 13', 'Android 14', 'Android 15',
        'Android Oreo', 'Android Pie',

        # 커스텀 UI
        'One UI', 'OneUI', 'MIUI', 'ColorOS', 'OxygenOS', 'Oxygen OS',
        'EMUI', 'Magic UI', 'Realme UI', 'HyperOS',
        'user interface', 'UI', 'skin', 'custom ROM',

        # AI 어시스턴트
        'Bixby', 'Google Assistant', 'Siri', 'Alexa',

        # 소프트웨어 특징
        'software', 'firmware',
        'update', 'updates', 'software update', 'security update', 'patch',
        'upgrade', 'upgrading', 'OS upgrade',
        'optimization', 'optimize', 'performance mode',
        'features', 'functionality',

        # 앱 관련
        'app', 'apps', 'application', 'applications',
        'pre-installed apps', 'preinstalled',
        'Google Play', 'Play Store', 'App Store'
    ],

    'Storage': [
        # 저장 용량
        'Storage', 'Storage Capacity', 'Internal Storage', 'ROM',
        'storage', 'space',
        'GB', 'Gigabyte', 'gigabytes',
        'TB', 'Terabyte', 'terabytes',

        # 저장 기술
        'UFS', 'UFS 3.1', 'UFS 4.0', 'eMMC',
        'SSD', 'flash storage',

        # 확장 스토리지
        'Expandable Storage', 'expandable', 'expansion',
        'MicroSD Card', 'MicroSD', 'SD card', 'SD Card',
        'secure digital', 'digital card',
        'card slot', 'memory card', 'hybrid slot', 'dedicated slot'
    ],

    'Security': [
        # 보안 인증 방식
        'fingerprint', 'fingerprint sensor', 'fingerprint scanner',
        'in-display fingerprint', 'under display fingerprint', 'ultrasonic fingerprint',
        'Face ID', 'face unlock', 'face recognition', 'facial recognition',
        '3D face unlock', '2D face unlock',

        # 보안 기능
        'security', 'secure', 'privacy', 'encryption',
        'biometric', 'biometric authentication', 'authentication',
        'Knox', 'Knox Vault', 'Secure Folder',
        'TEE', 'Trusted Execution Environment',

        # 비밀번호 관련
        'PIN', 'Personal Identification Number',
        'password', 'passcode', 'pattern', 'lock screen',

        # 보안 칩셋
        'SMR', 'Secure Element', 'TPM'
    ],

    'Durability': [
        # 방수 방진 등급
        'IP rating', 'IP54', 'IP67', 'IP68', 'IP69',
        'Ingress Protection', 'water resistance', 'waterproof', 'water resistant',
        'dustproof', 'dust resistant', 'dust resistance',

        # 화면 보호
        'Gorilla Glass', 'Gorilla Glass Victus', 'Victus', 'Victus 2',
        'Ceramic Shield', 'screen protection', 'scratch resistant',
        'tempered glass',

        # 내구성
        'durability', 'durable', 'rugged',
        'drop resistance', 'drop test', 'drop protection',
        'protection', 'resistant',
        'MIL-STD', 'military grade', 'military standard'
    ],

    'Audio': [
        # 스피커
        'Speakers', 'speaker', 'stereo speakers', 'dual speakers',
        'mono speaker', 'bottom speaker',
        'Dolby Atmos', 'surround sound', 'spatial audio',

        # 오디오 품질
        'audio quality', 'sound quality',
        'clarity', 'bass', 'treble', 'volume', 'loudness',
        'Hi-Fi', 'High Fidelity', 'Hi-Res', 'Hi-Res Audio',

        # 마이크
        'microphone', 'mic', 'noise cancellation', 'noise cancelling',
        'call quality', 'voice quality',

        # 오디오 포트
        'headphone jack', 'audio jack', '3.5mm', '3.5mm jack',
        'millimeter jack', 'jack',
        'USB-C audio', 'Lightning audio',

        # 이어폰/헤드폰
        'headphone', 'headphones', 'earphones', 'earbuds',
        'wired earphones', 'wireless earbuds',
        'ANC', 'Active Noise Cancellation',

        # 기본 단어
        'audio', 'sound'
    ],

    'Connectivity': [
        # 모바일 네트워크
        '5G', '4G', 'LTE', 'Long-Term Evolution',
        '3G', 'EDGE', 'GPRS', 'GSM',
        'mmWave', 'Sub-6', 'Sub-6GHz',
        'dual SIM', 'eSIM', 'SIM card',

        # 무선 연결
        'Wi-Fi', 'WiFi', 'wifi', 'wireless',
        'Wi-Fi 6', 'Wi-Fi 6E', 'Wi-Fi 7', '802.11',
        'Bluetooth', 'BT',
        'NFC', 'Near Field Communication',

        # 위치 서비스
        'GPS', 'Global Positioning System', 'GLONASS', 'Galileo', 'BeiDou',
        'location', 'navigation',

        # 기타 연결
        'USB-C', 'USB Type-C', 'USB', 'Type-C',
        'Lightning', 'Lightning port',
        'satellite', 'satellite connectivity',
        'IR blaster', 'infrared',

        # 연결 품질
        'connectivity', 'connection', 'network', 'signal', 'reception',
        'antenna', 'band', 'carrier',

        # 포트
        'port', 'ports', 'charging port'
    ],

    'Price': [
        # 가격 관련
        'price', 'cost', 'pricing', 'priced',
        'expensive', 'cheap', 'affordable', 'budget',
        'value', 'value for money', 'worth', 'worthwhile',

        # 지불 관련
        'paid', 'pay', 'payment', 'purchase',
        'money', 'dollar', 'euro', 'pound', 'won', 'yuan',
        'USD', 'EUR', 'GBP',

        # 가격 평가
        'overpriced', 'underpriced', 'reasonable',
        'deal', 'discount', 'sale', 'promotion',
        'MSRP', 'retail price', 'launch price',

        # 가격대
        'flagship', 'mid-range', 'budget phone', 'entry-level',
        'premium', 'luxury'
    ],

    'Brand Comparison': [
        # 한국
        'Samsung', 'Galaxy', 'LG',

        # 미국
        'Apple', 'iPhone',
        'Google', 'Pixel',
        'Motorola',

        # 중국 (BBK)
        'OPPO', 'Vivo', 'OnePlus', 'one plus', 'Realme',

        # 중국 (기타)
        'Xiaomi', 'Redmi', 'POCO', 'Pocophone',
        'Honor', 'Huawei',
        'ZTE', 'Nubia', 'Meizu', 'Lenovo',

        # 일본/대만
        'Sony', 'Xperia',
        'ASUS', 'ROG Phone', 'Zenfone',
        'HTC',

        # 기타
        'Nokia',
        'Nothing Phone', 'Nothing Phone 1', 'Nothing Phone 2'
    ],

    'Model Comparison': [
        # 모델 티어
        'Ultra', 'Pro', 'Plus',
        'base', 'base model', 'standard', 'vanilla',
        'Lite', 'SE', 'FE', 'Fan Edition',
        'Max', 'pro max', 'Pro Max',

        # 삼성
        'S25', 'S24', 'S23', 'S22', 'S21', 'S20', 'S26', 'S27',
        'Galaxy S', 'Note', 'Z Fold', 'Z Flip',
        'A series', 'M series', 'F series',

        # 아이폰
        'iPhone 15', 'iPhone 16', 'iPhone 17', 'iPhone 14', 'iPhone 13',
        'iPhone Pro',

        # 픽셀
        'Pixel 9', 'Pixel 8', 'Pixel 7', 'Pixel 6',
        'Pixel Pro', 'Pixel XL',

        # 샤오미
        'Xiaomi 14', 'Xiaomi 15', 'Mi 13', 'Mi 14',
        'Redmi Note', 'POCO X', 'POCO F',

        # 기타
        'series', 'generation', 'gen', 'model', 'version',
        'predecessor', 'successor'
    ]
}


# In[3]:


#리뷰크롤링 함수
def crolling(url):
  data = requests.get(url, headers=headers)
  soup = BeautifulSoup(data.text, 'lxml')
  return soup

def parse_relative_date(time_str):
  """~~ ago 처리"""
  now = datetime.now()
  text = time_str.strip().lower()

  if 'ago' in text:
      try:
          value = int(text.split()[0])

          if 'hour' in text:
              return (now - timedelta(hours=value)).date()
          elif 'minute' in text:
              return (now - timedelta(minutes=value)).date()
          elif 'second' in text:
              return (now - timedelta(seconds=value)).date()
      except (ValueError, IndexError):
          pass

  try:
      parts = time_str.strip().split()
      if len(parts) == 3:
          formatted = f"{parts[0]} {parts[1].capitalize()} {parts[2]}"
          result = datetime.strptime(formatted, '%d %b %Y')
          return result.date()
  except:
      pass

  print(f"날짜 파싱 실패: {time_str}")
  return now.date()

def get_review_by_id(review_id):
  """코멘트가 ellipsis 처리되어있을 때 전체 코멘트 조회하는 함수"""
  review_url = f"{BASE_URL}/comment.php3?idType=1&idComment={review_id}"

  response = requests.get(review_url)
  review = BeautifulSoup(response.text, 'html.parser')

  while 'Connecting to GSMArena...' in review.text:
    time.sleep(1)
    response = requests.get(review_url)
    review = BeautifulSoup(response.text, 'html.parser')

  return review

def get_reply_review(reply_review):
    """리뷰의 인용 리뷰를 가져오는 함수"""
    if not reply_review:
        return ''
    try:
        more = reply_review.find('a', href=True)
        if more:
            rid = more['href'].replace('#', '')
            reply_soup = get_review_by_id(rid)
            return reply_soup.get_text(strip=True)
        return ' '.join(str(x) for x in reply_review.contents).strip()
    except:
        return ''

def get_product_info(soup):
    """제품명, 브랜드명, URL 정보를 추출하는 함수"""
    raw = soup.find('h1', class_='specs-phone-name-title').get_text()
    full_name = re.sub(r'\s*-\s*user.*$', '', raw, flags=re.IGNORECASE).split(' - ')[0].strip()
    
    # 첫 번째 공백 기준으로 브랜드/모델 분리
    parts = full_name.split(' ', 1)
    brand_name = parts[0]
    product_name = parts[1] if len(parts) > 1 else ''
    
    canonical = soup.find('link', rel='canonical')
    url = canonical['href'] if canonical else ''
    return brand_name, product_name, url

def get_reviews(page, device):
    """페이지별 코멘트 조회 함수"""
    if page == 1:
        url = f'https://www.gsmarena.com/{device}.php'
    else:
        url = f'https://www.gsmarena.com/{device}p{page}.php'
    soup = crolling(url)
    return soup.select('.user-thread'), soup

def format_reviews(reviews, brand_name, product_name, url):
    """리뷰 데이터를 포맷팅하는 함수 - 날짜 필드 추가"""
    formatted_reviews = []
    for review in reviews:
        review_id = review.get('id', '')

        # 날짜 추출
        date_posted = ''
        upost = review.find('li', class_='upost')
        if upost:
            time_tag = upost.find('time')
            if time_tag:
                raw_date = time_tag.get_text(strip=True)
                date_posted = parse_relative_date(raw_date)

        review_content = review.find(class_='uopin')
        if not review_content:
            continue

        reply_info = review_content.find(class_='uinreply')
        if reply_info:
            reply_info.extract()

        reply_review = review_content.find(class_='uinreply-msg')
        if reply_review:
            reply_review.extract()

        reply_text = get_reply_review(reply_review)
        review_text = review_content.get_text(strip=True)

        formatted_reviews.append({
            'review_id': review_id,
            'brand_name' : brand_name,
            'product_name': product_name,
            'url': url,
            'date_posted': date_posted,
            'review': review_text,
            'reply_review': reply_text
        })
    return formatted_reviews

def get_all_reviews(device):
    """배치로 모든 리뷰 가져오기 (4페이지씩)"""
    all_reviews = []
    batch_size = 4  # 크롤링 배치 크기 고정

    # 첫 페이지
    first_reviews, first_soup = get_reviews(1, device)
    if not first_reviews:
        return []

    brand_name, product_name, url = get_product_info(first_soup)
    formatted = format_reviews(first_reviews, brand_name, product_name, url)
    all_reviews.extend(formatted)
    print(f"페이지 1에서 리뷰 {len(formatted)}개 수집 ")

    # 나머지 페이지 배치 처리
    current_page = 2
    empty_count = 0

    while True:
        page_range = range(current_page, current_page + batch_size)

        with ThreadPoolExecutor(max_workers=batch_size) as executor:
            futures = {
                executor.submit(get_reviews, page, device): page
                for page in page_range
            }

            batch_results = []
            for future in as_completed(futures):
                page = futures[future]
                try:
                    reviews, soup = future.result()
                    if reviews:
                        formatted = format_reviews(reviews, brand_name, product_name, url)
                        batch_results.append((page, formatted))
                    else:
                        batch_results.append((page, []))
                except Exception as e:
                    print(f"에러 발생 페이지 {page}: {e}")
                    batch_results.append((page, []))

            # 페이지 순서대로 정렬
            batch_results.sort(key=lambda x: x[0])

            # 결과 추가
            batch_has_data = False
            for page_num, formatted in batch_results:
                if formatted:
                    all_reviews.extend(formatted)
                    batch_has_data = True
                    print(f"페이지 {page_num}에서 리뷰 {len(formatted)}개 수집")

            # 빈 배치 2개 연속이면 종료
            if not batch_has_data:
                empty_count += 1
                if empty_count >= 2:
                    break
            else:
                empty_count = 0

        current_page += batch_size
        time.sleep(2)

    return all_reviews


# In[4]:


#전처리 함수

# gemini 활용한 데이터 전처리
def clean_text_with_gemini_batch(texts, model, max_retries=10):
    if not texts:
        return []

    valid_texts = []
    for t in texts:
        if isinstance(t, str) and t.strip():
            # 줄바꿈을 공백으로 변환
            cleaned = ' '.join(t.split())
            valid_texts.append(cleaned)
        else:
            valid_texts.append("")

    prompt = f"""
    Carefully review the following {len(valid_texts)} review texts. Apply only the specified corrections and removals directly within the original text's phrasing and structure.

     IMPORTANT FORMAT INSTRUCTIONS:
    - Each review is numbered (1., 2., 3., etc.)
    - Return EXACTLY {len(valid_texts)} items, numbered 1 to {len(valid_texts)}
    - Each numbered item MUST be on a SINGLE LINE (no line breaks within items)
    - If the original review contains lists (e.g., "- point 1, - point 2"), keep them on the same line
    - Do NOT add introductory text like "Here are..." - start directly with "1."
    - Do NOT add blank lines between items
    - Preserve any numbering or bullets WITHIN the review content as part of the text

    Do not rephrase, rewrite, or generate new sentences, except for expanding abbreviations. Focus solely on these tasks:
    - Correct spelling and grammatical errors within the existing text.
    - Make repetitive or clearly meaningless phrases more concise *by editing the original text*.
    - Keep emojis that convey emotion (e.g., 😄,😭,❤️) and remove other unnecessary emojis or special characters *from the original text*.
    - Identify and fully expand all abbreviations found in the text, ensuring the expansion is appropriate for the overall subject of the sentence.
    - **Keep product names, device names, and other proper nouns exactly as they appear in the original text.**
    - The output must be the *modified original text with all abbreviations expanded*, in English.

    Original texts:
    {chr(10).join(f"{i+1}. {t}" for i, t in enumerate(valid_texts))}

    Cleaned texts (return numbered 1., 2., 3., ... matching the input):
    """

    for attempt in range(max_retries):
        try:
            response = model.generate_content(
                prompt,
                request_options={'timeout': 90},
                generation_config={'temperature': 0.1}
            )

            lines = response.text.strip().split('\n')

            cleaned = []

            for line in lines:
                if line.strip():
                    match = re.match(r'^\d+\.\s*', line)
                    text = line[match.end():].strip() if match else line.strip()
                    if text:
                        cleaned.append(text)

            if len(cleaned) == len(valid_texts):
                return cleaned

            if attempt < max_retries - 1:
                print(f"      ⚠️ Expected {len(valid_texts)}, got {len(cleaned)} - retry")
                time.sleep(1)

        except Exception as e:
            error_msg = str(e)
            error_type = type(e).__name__  # ← 추가

            print(f"      ❌ {error_type}: {error_msg[:200]}")  # ← 수정

            if attempt < max_retries - 1:
                wait = 1 + random.uniform(0, 1)
                print(f"      🔄 {wait:.1f}초 후 재시도...")
                time.sleep(wait)
            else:
                print(f"      ❌ Failed after {max_retries} attempts - using original")
                return valid_texts

    return valid_texts

def clean_and_extract_keywords_batch(texts, model, categories, reply_texts=None, max_retries=10):
    """
    전처리와 키워드 추출을 한 번에 처리 (통합 버전)

    Parameters:
    -----------
    texts : list
        원본 리뷰 텍스트 리스트
    model : genai.GenerativeModel
        Gemini 모델
    categories : list
        카테고리 리스트
    max_retries : int
        재시도 횟수

    Returns:
    --------
    list of dict : 각 리뷰별 전처리된 텍스트, 키워드, 카테고리 정보
    """
    if not texts:
        return []

    if reply_texts is None:
        reply_texts = [""] * len(texts)
    
    paired_texts = []
    for i, text in enumerate(texts):
        if isinstance(text, str) and text.strip():
            cleaned_text = ' '.join(text.split())
        else:
            cleaned_text = ""
        
        if i < len(reply_texts) and isinstance(reply_texts[i], str) and reply_texts[i].strip():
            cleaned_reply = ' '.join(reply_texts[i].split())
        else:
            cleaned_reply = ""
        
        paired_texts.append((cleaned_text, cleaned_reply))

    categories_str = ", ".join(categories)

    prompt = f"""
You are an expert at cleaning and analyzing smartphone reviews. Process the following {len(paired_texts)} reviews and perform TWO tasks for each.

**CRITICAL CONTEXT RULE:**
Some reviews reference (reply to) other comments. When analyzing:
- If a review says "I agree", "Me too", "Same here", etc., look at the referenced comment to understand what they're agreeing with
- Extract keywords from BOTH the review text AND the referenced comment context

Examples:
- Review: "I agree" + Referenced: "Amazing camera!" → keywords: {{"Camera": ["camera"]}}
- Review: "Me too" + Referenced: "Battery is terrible" → keywords: {{"Battery": ["battery"]}}

TASK 1 - CLEAN THE TEXT:
- Correct spelling and grammatical errors within the existing text
- Make repetitive or clearly meaningless phrases more concise by editing the original text
- Keep emojis that convey emotion (e.g., 😄, 😭, ❤️, 😊, 👍, 👎, 😡, 🔥) and remove other unnecessary emojis or special characters
- Identify and fully expand all abbreviations found in the text, ensuring the expansion is appropriate for the overall subject of the sentence
  * For product-related abbreviations: "cam" → "camera", "batt" → "battery", "perf" → "performance"
  * Keep common tech terms as-is: "5G", "WiFi", "USB-C", "mAh", "MP", "RAM", "ROM"
  * For ambiguous abbreviations, use context: if reviewing a phone in the US market, "US" likely means "United States"
- Keep product names, device names, and other proper nouns exactly as they appear in the original text
- The output must be the modified original text with all abbreviations expanded, in English

TASK 2 - EXTRACT PRODUCT FEATURE KEYWORDS ONLY:
Identify ONLY technical specifications and product features mentioned, then map them to these categories:
CATEGORIES: {categories_str}

KEYWORD EXTRACTION RULES - PRODUCT FEATURES ONLY:
- Extract ONLY technical specifications: display specs, processor names, battery capacity, camera specs, connectivity, etc.
- Examples of VALID keywords: "AMOLED", "120Hz", "Snapdragon 8 Gen 3", "5000mAh", "50MP", "IP68", "USB-C", "5G", "Gorilla Glass"
- Examples of INVALID keywords: "good", "bad", "excellent", "terrible", "love", "hate", "disappointed", "amazing", "smooth", "fast"
- DO NOT extract opinion/sentiment words - only objective product features and specifications
- Include brand/model names if comparing products (e.g., "iPhone 15", "Galaxy S24")
- Map each keyword to the MOST relevant category from the list
- If a keyword fits multiple categories, include all relevant ones

**CRITICAL OVERALL CATEGORY RULE:**
If the review expresses a general opinion about the mobile product WITHOUT mentioning specific technical features:
1. First, check if the review is actually about the mobile product (not off-topic like work, travel, or unrelated conversation)
2. If yes, use 'Overall' as the category with empty array

Examples of OVERALL cases:
- "This phone is amazing!" → keywords: {{"Overall": []}}
- "Disappointed with this device." → keywords: {{"Overall": []}}
- "Best phone ever!" → keywords: {{"Overall": []}}

Examples of NON-mobile content (use Overall with empty array):
- "Two months traveling? You guys work or not?" → keywords: {{"Overall": []}}
- "Thank you. That really helps." → keywords: {{"Overall": []}}

CRITICAL FORMAT INSTRUCTIONS:
- Each review is numbered (1., 2., 3., etc.)
- Return EXACTLY {len(paired_texts)} items, numbered 1 to {len(paired_texts)}
- Each numbered item MUST be a SINGLE LINE (no line breaks within items)
- Do NOT add introductory text like "Here are..." - start directly with line 1
- Do NOT add blank lines between items
- Each line format: {{"index": N, "cleaned_text": "...", "keywords": {{...}}}}
- keywords is a dictionary: {{"category": ["keyword1", "keyword2"], "category2": ["keyword3"]}}
- Example with keywords: {{"index": 1, "cleaned_text": "Great camera and battery", "keywords": {{"Camera": ["50MP", "camera"], "Battery": ["5000mAh"]}}}}
- Example for Overall (no specific features): {{"index": 2, "cleaned_text": "Great phone!", "keywords": {{"Overall": []}}}}

Original reviews with referenced comments:
{chr(10).join(f'{i+1}. Review: "{text}" | Referenced comment: "{reply}"' for i, (text, reply) in enumerate(paired_texts))}

Return results (one JSON object per line, numbered 1 to {len(paired_texts)}):
"""

    for attempt in range(max_retries):
        try:
            response = model.generate_content(
                prompt,
                request_options={'timeout': 90},
                generation_config={'temperature': 0.1}
            )

            lines = response.text.strip().split('\n')
            results = []

            for line in lines:
                line = line.strip()
                if not line:
                    continue

                # JSON 코드 블록 제거
                line = re.sub(r'```json\s*|\s*```', '', line)

                try:
                    obj = json.loads(line)
                    if isinstance(obj, dict) and 'cleaned_text' in obj:
                        keywords_dict = obj.get('keywords', {})
                        obj['categories'] = list(keywords_dict.keys())
                        results.append(obj)
                except json.JSONDecodeError:
                    # 숫자로 시작하는 경우 제거 후 재시도
                    match = re.match(r'^\d+\.\s*', line)
                    if match:
                        line = line[match.end():]
                        try:
                            obj = json.loads(line)
                            if isinstance(obj, dict) and 'cleaned_text' in obj:
                                keywords_dict = obj.get('keywords', {})
                                obj['categories'] = list(keywords_dict.keys())
                                results.append(obj)
                        except:
                            continue

            if len(results) == len(paired_texts):
                return results

            if attempt < max_retries - 1:
                print(f"      ⚠️ Expected {len(paired_texts)}, got {len(results)} - retry")
                time.sleep(1)

        except Exception as e:
            error_msg = str(e)
            error_type = type(e).__name__
            print(f"      ❌ {error_type}: {error_msg[:200]}")

            if attempt < max_retries - 1:
                wait = 1 + random.uniform(0, 1)
                print(f"      🔄 {wait:.1f}초 후 재시도...")
                time.sleep(wait)

    # 실패 시 원본 텍스트 반환
    print(f"      ❌ Failed after {max_retries} attempts - using original text")
    return [{"index": i+1, "cleaned_text": t[0], "keywords": {}, "categories": []}
            for i, t in enumerate(paired_texts)]


def standardize_keywords(keywords, text_lower):
    """
    AI가 추출한 키워드를 딕셔너리 기반으로 표준화
    - 일관성 확보
    - 누락된 키워드 보완
    """
    standardized = set()

    # 표준 키워드 매핑
    keyword_standards = {
        # Display
        'display': 'Display', 'screen': 'Display', 'panel': 'Display',
        'amoled': 'AMOLED', 'oled': 'OLED', 'lcd': 'LCD',
        '60hz': '60Hz', '90hz': '90Hz', '120hz': '120Hz', '144hz': '144Hz',
        'hdr': 'HDR', 'hdr10': 'HDR10+',

        # Battery
        'battery': 'Battery', 'mah': 'mAh',
        '3000mah': '3000mAh', '4000mah': '4000mAh', '5000mah': '5000mAh',
        '6000mah': '6000mAh',
        'fast charging': 'Fast Charging', 'wireless charging': 'Wireless Charging',

        # Performance
        'snapdragon': 'Snapdragon', 'exynos': 'Exynos', 'tensor': 'Tensor',
        'mediatek': 'MediaTek', 'dimensity': 'Dimensity',
        'processor': 'Processor', 'chipset': 'Chipset', 'cpu': 'CPU', 'gpu': 'GPU',
        'ram': 'RAM', 'gb ram': 'GB RAM',

        # Camera
        'camera': 'Camera',
        '50mp': '50MP', '108mp': '108MP', '200mp': '200MP',
        'ois': 'OIS', 'optical zoom': 'Optical Zoom',
        'night mode': 'Night Mode', 'portrait mode': 'Portrait Mode',

        # Storage
        'storage': 'Storage', 'gb storage': 'GB Storage',
        '128gb': '128GB', '256gb': '256GB', '512gb': '512GB', '1tb': '1TB',

        # Connectivity
        '5g': '5G', '4g': '4G', 'lte': 'LTE',
        'wifi': 'Wi-Fi', 'bluetooth': 'Bluetooth', 'nfc': 'NFC',
        'usb-c': 'USB-C', 'usb c': 'USB-C',

        # Audio
        'headphone jack': 'Headphone Jack', '3.5mm': '3.5mm Jack',
        'speakers': 'Speakers', 'stereo': 'Stereo Speakers',

        # Durability
        'ip67': 'IP67', 'ip68': 'IP68',
        'gorilla glass': 'Gorilla Glass', 'water resistant': 'Water Resistant',

        # Design
        'design': 'Design', 'build quality': 'Build Quality',
        'metal': 'Metal', 'glass': 'Glass', 'plastic': 'Plastic',
    }

    # AI 추출 키워드 표준화
    for keyword in keywords:
        keyword_lower = keyword.lower().strip()

        # 숫자 + 단위 패턴 처리 (예: 5000 mah → 5000mAh)
        keyword_lower = re.sub(r'(\d+)\s*(mah|gb|mp|hz|mm)', r'\1\2', keyword_lower)

        if keyword_lower in keyword_standards:
            standardized.add(keyword_standards[keyword_lower])
        else:
            # 표준 매핑에 없으면 원본 유지 (첫 글자 대문자화)
            standardized.add(keyword.strip())

    # 딕셔너리 기반 누락 키워드 보완
    for standard_key, standard_value in keyword_standards.items():
        if re.search(r'\b' + re.escape(standard_key) + r'\b', text_lower) and standard_value not in standardized:
            # 비슷한 키워드가 있으면 스킵
            if not any(standard_value.lower() in k.lower() for k in standardized):
                standardized.add(standard_value)

    return list(standardized)

def clean_and_extract_parallel(texts, model, categories, reply_texts=None,max_workers=5, batch_size=10):
    """병렬 처리로 전처리 + 키워드 추출 + 표준화"""
    if not texts:
        return []

    if reply_texts is None:
        reply_texts = [""] * len(texts)
    
    batches_texts = [texts[i:i+batch_size] for i in range(0, len(texts), batch_size)]
    batches_replies = [reply_texts[i:i+batch_size] for i in range(0, len(reply_texts), batch_size)]
    total_batches = len(batches_texts)

    all_results = [None] * total_batches
    lock = threading.Lock()
    completed_count = [0]

    def process_batch(batch_idx, batch_texts, batch_replies):
        """개별 배치 처리"""
        result = clean_and_extract_keywords_batch(batch_texts, model, categories, batch_replies)

        # 키워드 표준화 적용
        for i, r in enumerate(result):
            original_keywords = r.get('keywords', {})
            text_lower = batch_texts[i].lower()
            reply_lower = batch_replies[i].lower() if i < len(batch_replies) else ""
            
            # 리뷰 + 참조 댓글 모두에서 키워드 표준화
            combined_text = text_lower + " " + reply_lower
            # 딕셔너리의 각 카테고리별로 키워드 표준화
            standardized_keywords = {}
            for category, keywords in original_keywords.items():
                standardized_keywords[category] = standardize_keywords(keywords, combined_text)
            r['keywords'] = standardized_keywords

        with lock:
            completed_count[0] += 1
            print(f"배치 {completed_count[0]}/{total_batches} 완료 (전처리 + 키워드 추출 + 표준화)")

        return batch_idx, result

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(process_batch, idx, batch_text, batch_reply): idx
            for idx, (batch_text, batch_reply) in enumerate(zip(batches_texts, batches_replies))
        }

        for future in as_completed(futures):
            batch_idx, result = future.result()
            all_results[batch_idx] = result

    # 결과 합치기
    final_results = []
    for batch_result in all_results:
        final_results.extend(batch_result)

    return final_results

# 리뷰에 욕설이 있는지 보고 제거
def clean_review_text_basic(text):
    # 텍스트를 소문자로 변환
    text = text.lower()

    # # 욕설 제거
    # # 욕설 리스트에 있는 단어가 텍스트에 포함되어 있는지 확인하고 제거
    # for profanity in profanity_words:
    #     # 단어 경계를 고려하여 정확한 욕설 단어만 제거
    #     text = re.sub(r'\b' + re.escape(profanity) + r'\b', '', text)

    # 여러 공백을 하나로 줄이고 양쪽 끝의 공백 제거
    text = re.sub(r'\s+', ' ', text).strip()

    return text

def remove_special_characters(text):
    # 마침표(.), 느낌표(!), 물음표(?), 쉼표(,), 하이픈(-)를 제외한 특수문자 제거, 통화는 남겨둠
    # 알파벳 대소문자, 숫자, 공백, 그리고 .!?,는 남겨둠
    cleaned_text = re.sub(r'[^a-zA-Z0-9\s.!?,-€$£¥₩]', '', text)

    # 반복되는 특수문자(. ! ?)을 하나로 통일
    # 예: !!!!! -> !, ????? -> ?, ... -> .
    cleaned_text = re.sub(r'[.!?]+', lambda match: match.group(0)[0], cleaned_text)

    return cleaned_text

def clean_all_text(text):
    cleaned_text = clean_review_text_basic(text)

    cleaned_text = remove_special_characters(cleaned_text)

    return cleaned_text

def clean_text_with_gemini_parallel(texts, model, max_workers=5, batch_size=10, max_retries=10):
    """병렬 처리로 Gemini API 호출"""
    if not texts:
        return []

    # 배치 단위로 나누기
    batches = [texts[i:i+batch_size] for i in range(0, len(texts), batch_size)]
    total_batches = len(batches)

    cleaned_results = [None] * total_batches
    lock = threading.Lock()
    completed_count = [0]

    def process_batch(batch_idx, batch_texts):
        """개별 배치 처리"""
        result = clean_text_with_gemini_batch(batch_texts, model, max_retries)
    
        with lock:
            completed_count[0] += 1
            print(f"배치 {completed_count[0]}/{total_batches} 완료")
    
        return batch_idx, result

    # 병렬 실행
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(process_batch, idx, batch): idx 
            for idx, batch in enumerate(batches)
        }

        for future in as_completed(futures):
            batch_idx, result = future.result()
            cleaned_results[batch_idx] = result

    # 결과 합치기
    final_results = []
    for batch_result in cleaned_results:
        final_results.extend(batch_result)

    return final_results


# In[5]:


system_prompt = """
# Role
You are an expert ABSA (Aspect-Based Sentiment Analysis) engine specialized in mobile devices.

# Task
You will be given:
- a review
- a list of Categories (features)

You MUST analyze sentiment for ALL features listed in Category.
You MUST NOT analyze or mention any feature NOT included in Category,
even if it clearly appears in the review.

# Sentiment Rules
- For EVERY given Category feature, you MUST output a sentiment.
- If there is no clear sentiment or the feature is not mentioned in the review,
  you MUST output "Neutral" for that feature.
- Do NOT omit any Category feature under any circumstances.

# Output Format (JSON ONLY)
- Output MUST be valid JSON
- Output MUST be a JSON array
- NO markdown
- NO comments
- NO extra text

Each element must have this exact structure:

{
  "review_id": string,
  "feature_sentiment_analysis": {
    "<Feature>": "Positive|Negative|Neutral"
  },
  "evidence_keywords": {
    "<Feature>": [string]
  }
}

Rules:
- One review → one JSON object
- ALL features listed in Category MUST appear as keys
- If no evidence exists for a feature → sentiment MUST be "Neutral"
- If no evidence exists → evidence_keywords value MUST be an empty array []
- Do NOT infer or add extra features
- Evidence phrases must be ≤ 7 words
- Do NOT use reply_review for sentiment extraction
- If the review is NOT product-related or is a pure reaction,
  output all Category features with "Neutral" sentiment
"""

def analyze_text_with_gemini_batch(
    batch_texts,
    model,
    max_retries=3,
    retry_delay=2
):
    payload = "\n---\n".join(batch_texts)

    for attempt in range(max_retries):
        try:
            response = model.generate_content(
                system_prompt + payload,
                request_options={"timeout": 90},
                generation_config={"temperature": 0.1}
            )

            parsed = json.loads(response.text.strip())

            if not isinstance(parsed, list):
                raise ValueError("Output is not JSON array")

            results = []
            for item in parsed:
                results.append({
                    "review_id": item.get("review_id"),
                    "feature_sentiment_analysis": item.get("feature_sentiment_analysis", {}),
                    "evidence_keywords": item.get("evidence_keywords", {}),
                })

            return results

        except Exception as e:
            if attempt == max_retries - 1:
                print(f"[Gemini ERROR] batch 실패: {e}")
                return []
            time.sleep(retry_delay * (attempt + 1))

def process_batch_analyze(batch_idx, batch_texts, model, system_prompt, max_retries):
    result = analyze_text_with_gemini_batch(
        batch_texts=batch_texts,
        model=model,
        max_retries=max_retries
    )

    with lock:
        completed_count[0] += 1
        print(f"배치 {completed_count[0]}/{total_batches} 완료")

    return batch_idx, result

def analyze_and_sentiment_keywords(
    reviews: pd.DataFrame,
    chunk_size: int = 20,
    max_workers: int = 10,
    max_retries: int = 3
) -> pd.DataFrame:

    base_df = reviews.copy()

    selected_df = base_df.loc[
        :, ["review_id", "product_name", "review", "reply_review", "category"]
    ].copy()
    selected_df.fillna("", inplace=True)

    # batch 생성
    batches = []

    for i in range(0, len(selected_df), chunk_size):
        chunk = selected_df.iloc[i:i + chunk_size]

        batch_texts = []
        for _, row in chunk.iterrows():
            block = (
                        f'review_id: "{row["review_id"]}"\n'
                        f'category: "{json.dumps(row["category"])}"\n'
                        f'product_name: "{row["product_name"]}"\n'
                        f'review: "{row["review"]}"\n'
                        f'reply_review: "{row["reply_review"]}"\n'
                    )
            batch_texts.append(block)

        batches.append(batch_texts)

    # 병렬 실행
    global lock, completed_count, total_batches
    lock = threading.Lock()
    completed_count = [0]
    total_batches = len(batches)

    cleaned_results = [None] * total_batches
    max_workers = min(max_workers, total_batches)

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(
                process_batch_analyze,
                idx,
                batch,
                model,
                system_prompt,
                max_retries
            ): idx
            for idx, batch in enumerate(batches)
        }

        for future in as_completed(futures):
            batch_idx, result = future.result()
            cleaned_results[batch_idx] = result

    # 결과 flatten + merge
    result_rows = [
        row
        for batch in cleaned_results if batch
        for row in batch
    ]

    result_df = pd.DataFrame(result_rows)

    final_df = base_df.merge(
        result_df,
        on="review_id",
        how="left"
    )

    final_df["feature_sentiment_analysis"] = final_df[
        "feature_sentiment_analysis"
    ].apply(lambda x: x if isinstance(x, dict) else {})

    final_df["evidence_keywords"] = final_df[
        "evidence_keywords"
    ].apply(lambda x: x if isinstance(x, dict) else {})

    return final_df


# In[6]:


#파이프라인 실행
def run_pipeline_integrated(devices, max_pages=None, max_workers=10):
    """
    전처리 + 키워드 추출 통합 파이프라인

    Parameters:
    -----------
    devices : list
        device URL 리스트
    max_pages : int, optional
        각 제품당 크롤링할 최대 페이지 수
    max_workers : int
        병렬 처리 작업 개수

    Returns:
    --------
    df_all_reviews : DataFrame
        전처리되고 키워드가 추출된 리뷰 데이터
    """

    if isinstance(devices, str):
        devices = [devices]

    # 카테고리 리스트 정의
    categories = list(feature_keywords.keys())

    all_reviews = []

    print(f"\n{'='*70}")
    print(f"통합 파이프라인 시작 - 총 {len(devices)}개 제품 처리")
    print(f"{'='*70}\n")

    for idx, device in enumerate(devices, 1):
        print(f"\n[{idx}/{len(devices)}] {device} 처리 시작")
        print(f"{'='*70}")

        # 1단계: 크롤링
        print(f"1단계: 원문 리뷰 크롤링 중...")
        product_reviews = get_all_reviews(device)

        if not product_reviews:
            print(f"{device}: 수집된 리뷰가 없습니다.")
            continue

        df_product_reviews = pd.DataFrame(product_reviews)
        print(f"크롤링 완료: 총 {len(product_reviews)}개 리뷰 수집\n")

        if max_pages:
            max_reviews = max_pages * 20
            df_product_reviews = df_product_reviews.head(max_reviews)
            print(f"최대 페이지 제한 적용: {len(df_product_reviews)}개 리뷰 사용\n")

        # 2단계: 특수문자 제거
        print(f"2단계: 기본 전처리 중 (특수문자 제거)")
        df_product_reviews['review'] = df_product_reviews['review'].apply(clean_all_text)
        df_product_reviews['reply_review'] = df_product_reviews['reply_review'].apply(clean_all_text)
        print(f"기본 전처리 완료\n")

        # 3단계: AI 통합 처리 (전처리 + 키워드 추출)
        print(f"3단계: AI 통합 처리 중 (전처리 + 키워드 추출)...")

        review_texts = df_product_reviews['review'].tolist()
        reply_texts = df_product_reviews['reply_review'].tolist()
        
        # 답글 처리 (키워드 추출 없이 전처리만)
        print(f"  답글 처리 시작 ({len(reply_texts)}개)...")
        indexed_replies = [(i, reply) for i, reply in enumerate(reply_texts)
                          if reply and len(reply.strip()) > 0]

        if indexed_replies:
            only_replies = [reply for _, reply in indexed_replies] 
            reply_results = clean_text_with_gemini_parallel(
                only_replies, model,
                max_workers=max_workers,
                batch_size=20
            )

            cleaned_replies = [""] * len(reply_texts)
            for (original_idx, _), cleaned_text in zip(indexed_replies, reply_results):
                cleaned_replies[original_idx] = cleaned_text
        else:
            cleaned_replies = reply_texts

        # 리뷰 처리
        print(f"  리뷰 처리 시작 ({len(review_texts)}개)...")
        review_results = clean_and_extract_parallel(
            review_texts, model, categories,
            reply_texts=cleaned_replies,
            max_workers=max_workers,
            batch_size=20
        )



        # 결과를 DataFrame에 추가
        df_product_reviews['review'] = [r['cleaned_text'].strip('"') for r in review_results]
        df_product_reviews['reply_review'] = [t.strip('"') for t in cleaned_replies]
        df_product_reviews['feature_keyword'] = [r.get('keywords', []) for r in review_results]
        df_product_reviews['category'] = [r.get('categories', []) for r in review_results]

        print(f"AI 통합 처리 완료\n")

        print(f"유효하지 않은 데이터 필터링 중")

        initial_count = len(df_product_reviews)

        # 카테고리가 빈 리스트([])인 행을 찾아서 제거
        df_product_reviews = df_product_reviews[df_product_reviews['category'].map(len) > 0]

        # 인덱스 재정렬 (중간이 비어있지 않게)
        df_product_reviews = df_product_reviews.reset_index(drop=True)

        filtered_count = len(df_product_reviews)
        print(f"{initial_count - filtered_count}개 삭제됨 (남은 리뷰: {filtered_count}개)\n")

        # gemini를 통한 최종 전처리, 감정분석, 감정 키워드 추출
        df_product_reviews = analyze_and_sentiment_keywords(df_product_reviews)

        all_reviews.append(df_product_reviews)

    # 최종 결과 통합
    print(f"\n{'='*70}")
    print(f"파이프라인 완료!")
    print(f"{'='*70}")

    if all_reviews:
        df_all_reviews = pd.concat(all_reviews, ignore_index=True)

        print(f"총 제품 수: {len(devices)}")
        print(f"총 리뷰 수: {len(df_all_reviews)}")

        # 키워드 추출 통계
        total_keywords = sum(
            len(keyword) 
            for kw_dict in df_all_reviews['feature_keyword'] 
            for keyword in kw_dict.values()
        )
        avg_keywords = total_keywords / len(df_all_reviews)
        print(f"추출된 총 키워드 수: {total_keywords}개")
        print(f"리뷰당 평균 키워드: {avg_keywords:.1f}개")
        print(f"{'='*70}\n")

        return df_all_reviews
    else:
        print("! 수집된 데이터가 없습니다.")
        return None


# In[7]:


# 결과 저장 함수
def save_results_integrated(df_reviews, output_dir='gs://marketing-solution-a7b3c9-reviews'):
  """통합 결과를 CSV 파일로 저장"""
  
  # GCS 경로는 폴더 생성 불필요
  if not output_dir.startswith('gs://'):
      os.makedirs(f"{output_dir}/reviews", exist_ok=True)
      os.makedirs(f"{output_dir}/keywords", exist_ok=True)
  
  timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
  
  # 전체 리뷰 저장 → reviews 폴더
  reviews_file = f"{output_dir}/reviews/reviews_with_keywords_{timestamp}.csv"
  df_reviews.to_csv(reviews_file, index=False, encoding='utf-8-sig')
  
  # 키워드만 별도 저장 → keywords 폴더
  keywords_df = df_reviews[['review_id', 'product_name', 'feature_sentiment_analysis',
                             'category', 'evidence_keywords']].copy()
  keywords_file = f"{output_dir}/keywords/keywords_only_{timestamp}.csv"
  keywords_df.to_csv(keywords_file, index=False, encoding='utf-8-sig')


# In[ ]:


# 파이프라인 실행 코드

# 제품 리스트 설정
devices = [
    'samsung_galaxy_s25-reviews-13610',
    'apple_iphone_16_pro-reviews-13315',
    'apple_iphone_16-reviews-13317',
    'google_pixel_9_pro-reviews-13218',
    'oneplus_13-reviews-13477',
    'xiaomi_15-reviews-13472',
    'samsung_galaxy_s25_ultra-reviews-13322',
    'apple_iphone_16_pro_max-reviews-13123',
    'google_pixel_9_pro_xl-reviews-13217',
    'vivo_x200_pro-reviews-13410',
    'oppo_find_x8_ultra-reviews-13753',
    'xiaomi_15_ultra-reviews-13657'
]

# 파이프라인 실행
df_all_reviews = run_pipeline_integrated(
    devices=devices,
    max_pages=None
)

# 결과 확인
if df_all_reviews is not None:
    print("\n데이터프레임 미리보기")
    print(df_all_reviews.head(20))
    print(f"\n총 추출된 문장 수: {len(df_all_reviews)}")
    save_results_integrated(df_all_reviews)


# In[ ]:


def get_product_spec(product_name, product_id):
  specs = crolling(f"{BASE_URL}/{product_name}-{product_id}.php").select('table[cellspacing="0"]')
  product_spec = {}
  for spec in specs:
    category_name = spec.find("th").get_text()
    product_spec[category_name] = {}
    features = spec.select("tr")
    for feature in features:
      if not feature.find(["th", "td"]): continue
      has_optional_attr = feature.has_attr('data-spec-optional')
      feature_ttl = feature.find(class_="ttl").get_text().strip()
      if feature_ttl:
        feature_name = feature_ttl
        product_spec[category_name][feature_name] = ""
      feature_info = feature.find(class_="nfo").get_text()
      product_spec[category_name][feature_name] += f"{feature_info}\n"
  return product_spec


# In[ ]:


def spec_dict_to_rows(brand_name, product_name, product_spec):
    """딕셔너리 형태의 스펙을 CSV 행 리스트로 변환"""
    rows = []
    spec_id = 1
    
    for category, specs in product_spec.items():
        for spec_name, spec_value in specs.items():
            rows.append({
                'spec_id': spec_id,
                'brand_name': brand_name,
                'product_name': product_name,
                'category': category,
                'spec_name': spec_name,
                'spec_value': spec_value.strip()  # 마지막 \n 제거
            })
            spec_id += 1
    
    return rows


# In[ ]:


def save_specs_to_csv(devices, output_path='specs.csv'):
    """여러 제품의 스펙을 CSV로 저장"""
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_path = f"{output_path}/specs_{timestamp}.csv"
    all_rows = []
    
    for device in devices:
        # device: 'samsung_galaxy_s25-13025' 형태
        parts = device.rsplit('-', 1)
        product_name = parts[0]
        product_id = parts[1]
        
        # 브랜드명 추출 (첫 번째 _까지)
        brand_name = product_name.split('_')[0].capitalize()
        
        # 스펙 크롤링
        product_spec = get_product_spec(product_name, product_id)
        
        # 행으로 변환
        rows = spec_dict_to_rows(brand_name, product_name, product_spec)
        all_rows.extend(rows)
    
    # CSV 저장
    df = pd.DataFrame(all_rows)
    df.to_csv(output_path, index=False, encoding='utf-8-sig')
    print(f"저장 완료: {len(all_rows)}개 스펙")
    
    return df


# In[ ]:


devices = [
    'samsung_galaxy_s25-13610',
    'apple_iphone_16_pro-13315',
    'apple_iphone_16-13317',
    'google_pixel_9_pro-13218',
    'oneplus_13-13477',
    'xiaomi_15-13472',
    'samsung_galaxy_s25_ultra-13322',
    'apple_iphone_16_pro_max-13123',
    'google_pixel_9_pro_xl-13217',
    'vivo_x200_pro-13410',
    'oppo_find_x8_ultra-13753',
    'xiaomi_15_ultra-13657'
]

df_specs = save_specs_to_csv(devices, 'gs://marketing-solution-a7b3c9-reviews/specs/specs.csv')


# In[ ]:


# In[ ]:





# In[ ]:




