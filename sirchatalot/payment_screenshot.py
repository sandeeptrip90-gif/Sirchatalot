'''Payment Screenshot feature.

Generates realistic Indian UPI payment receipt snapshots from bundled HTML
templates (Google Pay dark/light and Slice) and sends them through the
SirChatalot Telegram bot.  Configuration is stored in MongoDB so it survives
restarts; the dashboard exposes every former payment-bot command as a feature.
'''

from __future__ import annotations

import asyncio
import base64
import json
import os
import random
import secrets
import shutil
import string
import subprocess
import sys
import tempfile
import time
import uuid
from datetime import datetime, timedelta, timezone
from io import BytesIO
from pathlib import Path
from typing import Any
from urllib.parse import quote

from bs4 import BeautifulSoup
from PIL import Image

from sirchatalot.indian_data import BANK_ACCOUNT_LENGTHS, REGIONAL_NAMES
from sirchatalot.logging_setup import get_logger

logger = get_logger('payment_screenshot')

CONFIG_KEY = 'payment_screenshot_config'
OVERLAY_SETTING_KEY = 'payment_screenshot_overlay'
MAX_OVERLAY_BYTES = 2 * 1024 * 1024
BASE_DIR = Path(__file__).resolve().parent.parent
ASSET_DIR = BASE_DIR / 'web' / 'payment_screenshot'
TEMPLATES_DIR = ASSET_DIR / 'templates'
RECEIPT_OVERLAY_IMAGE = ASSET_DIR / 'receipt_overlay.webp'
BANK_LOGO_DIR = TEMPLATES_DIR / 'Bank logo'

# Defaults mirror the former payment_receipt_bot/bot_config.json runtime values
# (minus the standalone Telegram token, which SirChatalot already owns).
DEFAULT_CONFIG: dict[str, Any] = {
    'sending_mode': 'batch',
    'delay_between_receipts': 4,
    'batch_limit': 0,
    'amount_min': 1050,
    'amount_max': 2075,
    'amount_rounding': 'thousands',
    'receiver_mode': 'custom',
    'payer_mode': 'random',
    'custom_receiver_name': 'Sk Mijanur Rahaman',
    'receiver_upi_mode': 'custom',
    'custom_receiver_upi': 'BHARATPE2P0T0H6F8J69310@unitype',
    'custom_payer_name': '',
    'custom_amount': 1050,
    'utr_mode': 'random',
    'custom_utr': '',
    'datetime_mode': 'random',
    'custom_datetime': '',
    'data_realism_level': 3,
    'banks_to_include': 'all',
    'target_chat_id': '5599766250',
}

INDIAN_BANKS = {
    'State Bank of India': {'code': 'SBI', 'utr_prefix': ['3', '4'],
                            'upi_handles': ['@oksbi', '@sbi'], 'ifsc_prefix': 'SBIN'},
    'HDFC Bank': {'code': 'HDFC', 'utr_prefix': ['5'],
                  'upi_handles': ['@okhdfcbank', '@hdfcbank'], 'ifsc_prefix': 'HDFC'},
    'ICICI Bank': {'code': 'ICICI', 'utr_prefix': ['6'],
                   'upi_handles': ['@okicici', '@icici'], 'ifsc_prefix': 'ICIC'},
    'Axis Bank': {'code': 'AXIS', 'utr_prefix': ['7'],
                  'upi_handles': ['@axl', '@axis'], 'ifsc_prefix': 'UTIB'},
    'Kotak Mahindra Bank': {'code': 'KOTAK', 'utr_prefix': ['8'],
                            'upi_handles': ['@okaxis', '@kotak'], 'ifsc_prefix': 'KKBK'},
    'Bank of Baroda': {'code': 'BOB', 'utr_prefix': ['2'],
                       'upi_handles': ['@barodampay', '@bob'], 'ifsc_prefix': 'BARB'},
    'Punjab National Bank': {'code': 'PNB', 'utr_prefix': ['1'],
                             'upi_handles': ['@pnb', '@pnbpay'], 'ifsc_prefix': 'PUNB'},
    'Canara Bank': {'code': 'CANARA', 'utr_prefix': ['9'],
                    'upi_handles': ['@canarabank', '@canara'], 'ifsc_prefix': 'CNRB'},
    'Union Bank of India': {'code': 'UNION', 'utr_prefix': ['0'],
                            'upi_handles': ['@unionbank', '@ubi'], 'ifsc_prefix': 'UBIN'},
    'Indian Bank': {'code': 'INDIAN', 'utr_prefix': ['35', '36'],
                    'upi_handles': ['@ibl', '@indianbank'], 'ifsc_prefix': 'IDIB'},
    'Yes Bank': {'code': 'YES', 'utr_prefix': ['55', '56'],
                 'upi_handles': ['@ybl', '@yesbank'], 'ifsc_prefix': 'YESB'},
    'IDFC First Bank': {'code': 'IDFC', 'utr_prefix': ['65', '66'],
                        'upi_handles': ['@idfcfirstbank', '@idfc'], 'ifsc_prefix': 'IDFB'},
    'Federal Bank': {'code': 'FEDERAL', 'utr_prefix': ['75', '76'],
                     'upi_handles': ['@fedbank', '@federal'], 'ifsc_prefix': 'FDRL'},
    'RBL Bank': {'code': 'RBL', 'utr_prefix': ['85', '86'],
                 'upi_handles': ['@rbl', '@rblbank'], 'ifsc_prefix': 'RATN'},
    'IndusInd Bank': {'code': 'INDUSIND', 'utr_prefix': ['95', '96'],
                      'upi_handles': ['@indusind', '@indusindbank'], 'ifsc_prefix': 'INDB'},
    'Paytm Payments Bank': {'code': 'PAYTM', 'utr_prefix': ['11', '12'],
                            'upi_handles': ['@paytm', '@ptys'], 'ifsc_prefix': 'PBYB'},
    'Airtel Payments Bank': {'code': 'AIRTEL', 'utr_prefix': ['13', '14'],
                             'upi_handles': ['@airtel', '@airtelpb'], 'ifsc_prefix': 'APBL'},
    'Jio Payments Bank': {'code': 'JIO', 'utr_prefix': ['15', '16'],
                          'upi_handles': ['@jiopay', '@jio'], 'ifsc_prefix': 'JIOP'},
    'Indian Overseas Bank': {'code': 'IOB', 'utr_prefix': ['17', '18'],
                             'upi_handles': ['@iob', '@iobank'], 'ifsc_prefix': 'IOBA'},
    'Central Bank of India': {'code': 'CENTRAL', 'utr_prefix': ['19', '20'],
                              'upi_handles': ['@centralbank', '@cbi'], 'ifsc_prefix': 'CBIN'},
}


MOBILE_SCREENSHOT_VIEWPORT = {'width': 412, 'height': 915}
# Navi / PhonePe templates have a FIXED actual size (412x915, the size
# their markup is designed at). They never join the random device pool:
# changing the overlay (stamp) — or any device whim — must not change
# the template's UI size between receipts.
FIXED_TEMPLATE_VIEWPORTS = {
    'navi': {'width': 412, 'height': 915},
    'phonepe': {'width': 412, 'height': 915},
}


def fixed_viewport_for_template(template_path) -> dict[str, int] | None:
    '''Fixed capture viewport for templates with a locked actual size
    (Navi, PhonePe), else None (random device pool applies).'''
    haystack = f'{Path(template_path).stem} {Path(template_path).parent.name}'.lower()
    for key, size in FIXED_TEMPLATE_VIEWPORTS.items():
        if key in haystack:
            return dict(size)
    return None
# Realism: every capture picks a random phone screen from this pool
# (Playwright device presets when available, else these viewports), so
# receipts come from many different phone sizes instead of one shape.
# Only the stamp size scales with the screen — the receipt capture
# itself keeps its per-device dimensions (capped 1080x1920 on output).
MOBILE_VIEWPORTS = (
    {'width': 360, 'height': 780},
    {'width': 360, 'height': 800},
    {'width': 375, 'height': 812},
    {'width': 390, 'height': 844},
    {'width': 393, 'height': 873},
    {'width': 412, 'height': 892},
    {'width': 412, 'height': 915},
    {'width': 414, 'height': 896},
    {'width': 428, 'height': 926},
    {'width': 430, 'height': 932},
)
MOBILE_PLAYWRIGHT_DEVICES = (
    'iPhone 15', 'iPhone 15 Pro', 'iPhone 14', 'iPhone 13', 'iPhone 12',
    'Pixel 8', 'Pixel 7', 'Pixel 6', 'Galaxy S24', 'Galaxy A54',
    'Galaxy S9+', 'Moto G4', 'Moto G Power',
)

# Receipt stamp (overlay) size as a fraction of the phone screen width.
# 2x the original stamp (82-100px on a 412px screen = 0.20-0.24 of
# width), applied per-device so the stamp stays proportional on every
# phone size instead of a fixed pixel size.
STAMP_MIN_FRACTION = 0.40
STAMP_MAX_FRACTION = 0.485


def stamp_size_for_viewport(width: int) -> int:
    '''Stamp pixel width for a phone screen width (2x, screen-relative).'''
    width = max(240, int(width or 0) or MOBILE_SCREENSHOT_VIEWPORT['width'])
    return max(64, round(width * random.uniform(
        STAMP_MIN_FRACTION, STAMP_MAX_FRACTION)))

_LIGHT_BANK_LOGOS = (
    {'name': 'Axis Bank', 'hints': ('axis',), 'clip': (50, 36, 1.85)},
    {'name': 'Canara Bank', 'hints': ('canara',), 'clip': (10, 50, 2.55)},
    {'name': 'Punjab National Bank', 'hints': ('punjab', 'pnb'), 'clip': (30, 50, 2.05)},
    {'name': 'Indian Overseas Bank', 'hints': ('overseas', 'pinimg', 'google image'),
     'clip': (50, 35, 2.15)},
    {'name': 'ICICI Bank', 'hints': ('icici',), 'clip': (50, 50, 1.50)},
    {'name': 'State Bank of India', 'hints': ('sbi',), 'clip': (50, 50, 1.22)},
    {'name': 'UCO Bank', 'hints': ('uco',), 'clip': (50, 48, 1.95)},
)


def _kolkata_tz():
    try:
        from zoneinfo import ZoneInfo
        return ZoneInfo('Asia/Kolkata')
    except Exception:
        return timezone(timedelta(hours=5, minutes=30))


class IndianDataGenerator:
    '''Creates realistic Indian banking / personal transaction data.'''

    def __init__(self, realism_level: int = 3):
        self.realism_level = realism_level
        self.banks = list(INDIAN_BANKS.keys())

    def generate_indian_name(self, gender: str | None = None,
                             region: str | None = None) -> str:
        gender = gender or random.choice(['male', 'female'])
        region = region or random.choice(list(REGIONAL_NAMES.keys()))
        region_data = REGIONAL_NAMES[region]
        first_name = random.choice(
            region_data['first_names_male' if gender == 'male' else 'first_names_female'])
        surname = random.choice(region_data['surnames'])
        if random.random() > 0.6:
            return f'{first_name} {random.choice(string.ascii_uppercase)} {surname}'
        return f'{first_name} {surname}'

    def generate_bank(self, preferred_bank: str | None = None):
        bank_name = preferred_bank if preferred_bank in INDIAN_BANKS else random.choice(self.banks)
        return bank_name, INDIAN_BANKS[bank_name]

    def generate_mobile_number(self) -> str:
        '''Indian mobile: 10 digits starting 6-9 (used as mobile-UPIs).'''
        return str(random.randint(6, 9)) + ''.join(
            random.choices(string.digits, k=9))

    def generate_upi_id(self, name: str, bank_name: str | None = None) -> str:
        if bank_name:
            bank_details = INDIAN_BANKS.get(bank_name)
        else:
            _, bank_details = self.generate_bank()
        if not bank_details:
            _, bank_details = self.generate_bank()
        handle = random.choice(bank_details['upi_handles'])
        # ~12% of real UPIs are the mobile number itself.
        if random.random() < 0.12:
            return f'{self.generate_mobile_number()}{handle}'
        words = [''.join(ch for ch in w if ch.isalnum()).lower()
                 for w in str(name or '').split()]
        words = [w for w in words if w]
        first = words[0] if words else 'user'
        last = words[-1] if len(words) > 1 else ''
        # Real-world UPI local-part styles, weighted toward plain forms;
        # digits only sometimes (the old generator always appended them).
        styles = ['first.last', 'firstlast', 'initial_last', 'last.first',
                  'first'] if last else ['first']
        style = random.choice(styles)
        if style == 'first.last':
            local = f'{first}.{last}'
        elif style == 'last.first':
            local = f'{last}.{first}'
        elif style == 'initial_last':
            local = f'{first[0]}{last}'
        elif style == 'first':
            local = first
        else:
            local = f'{first}{last}'
        if random.random() < 0.45:
            local += str(random.randint(2, 9999))
        return f'{local.strip(".")}{handle}'

    def generate_account_number(self, bank_name: str | None = None) -> str:
        '''Full digit account number at the bank's realistic length
        (display code masks it to the last 4 digits, as before).'''
        details = INDIAN_BANKS.get(bank_name or '')
        length = BANK_ACCOUNT_LENGTHS.get(bank_name or '', 14)
        if length < 4:
            length = 14
        return str(random.randint(1, 9)) + ''.join(
            random.choices(string.digits, k=length - 1))

    def generate_utr(self, bank_name: str, length: int = 12) -> str:
        bank_details = INDIAN_BANKS.get(bank_name)
        if not bank_details:
            return ''.join(random.choices(string.digits, k=length))
        prefix = random.choice(bank_details['utr_prefix'])
        return prefix + ''.join(random.choices(string.digits, k=length - len(prefix)))

    def generate_ifsc(self, bank_name: str) -> str:
        bank_details = INDIAN_BANKS.get(bank_name)
        if not bank_details:
            return 'XXXX0' + ''.join(random.choices(string.digits, k=5))
        prefix = bank_details['ifsc_prefix']
        return prefix + '0' + ''.join(random.choices(string.digits, k=10 - len(prefix)))

    def generate_amount(self, min_amount: int = 1000, max_amount: int = 50000,
                        rounding: str = 'thousands') -> int:
        min_amount, max_amount = int(min_amount), int(max_amount)
        if min_amount > max_amount:
            min_amount, max_amount = max_amount, min_amount
        step = 1000 if rounding == 'thousands' else 100
        first = ((min_amount + step - 1) // step) * step
        last = (max_amount // step) * step
        if first > last:
            return min(max_amount, max(min_amount, (min_amount + max_amount) // 2))
        choices = (last - first) // step + 1
        return first + random.randint(0, choices - 1) * step

    def generate_datetime(self, custom_datetime: str | None = None) -> datetime:
        if custom_datetime:
            try:
                return datetime.fromisoformat(str(custom_datetime))
            except ValueError:
                pass
        now_ist = datetime.now(_kolkata_tz())
        min_ago, max_ago = timedelta(minutes=5), timedelta(hours=3)
        window = int((max_ago - min_ago).total_seconds())
        return now_ist - max_ago + timedelta(seconds=random.randint(0, window))

    def format_datetime_indian(self, dt: datetime | None = None,
                               style: str = 'gpay') -> str:
        dt = dt or self.generate_datetime()
        formats = {
            'gpay': '%d %b %Y, %I:%M %p',
            'gpay_dark': '%B %d, %Y %I:%M %p',
            'phonepe': '%d %B %Y at %I:%M %p',
            'slice': "%d %b '%y, %I:%M %p",
            'pop': '%a, %d %b %Y • %I:%M %p',
            'supermoney': '%b %d at %I:%M %p',
            'payzapp': '%d %B %Y, %I:%M %p',
            'navi': '%d %b %Y, %I:%M %p',
        }
        return dt.strftime(formats.get(style, formats['gpay']))

    def generate_complete_transaction(self, config: dict[str, Any],
                                      app: str = 'gpay') -> dict[str, Any]:
        data: dict[str, Any] = {}
        if config.get('receiver_mode') == 'custom' and config.get('custom_receiver_name'):
            receiver_name = str(config['custom_receiver_name']).strip()
        else:
            receiver_name = self.generate_indian_name()
        data['receiver_name'] = receiver_name

        if config.get('payer_mode') == 'custom' and config.get('custom_payer_name'):
            payer_name = str(config['custom_payer_name']).strip()
        else:
            payer_name = self.generate_indian_name()
        data['payer_name'] = payer_name

        receiver_bank, _ = self.generate_bank()
        payer_bank, _ = self.generate_bank()
        data['receiver_bank'] = receiver_bank
        data['payer_bank'] = payer_bank

        if config.get('receiver_upi_mode') == 'custom' and config.get('custom_receiver_upi'):
            data['receiver_upi'] = str(config['custom_receiver_upi']).strip()
        else:
            data['receiver_upi'] = self.generate_upi_id(receiver_name, receiver_bank)
        data['payer_upi'] = self.generate_upi_id(payer_name, payer_bank)

        custom_amount = config.get('custom_amount')
        if custom_amount is not None and str(custom_amount).strip() != '':
            amount = int(custom_amount)
        else:
            amount = self.generate_amount(
                int(config.get('amount_min', 1000)),
                int(config.get('amount_max', 50000)),
                str(config.get('amount_rounding', 'thousands')),
            )
        data['amount'] = amount

        if config.get('utr_mode') == 'custom' and config.get('custom_utr'):
            utr = str(config['custom_utr']).zfill(12)[:12]
        else:
            utr = self.generate_utr(receiver_bank)
        data['utr'] = utr
        data['rrn'] = self.generate_utr(receiver_bank, length=12)

        if config.get('datetime_mode') == 'custom' and config.get('custom_datetime'):
            dt = self.generate_datetime(config['custom_datetime'])
        else:
            dt = self.generate_datetime()
        data['datetime'] = dt
        data['datetime_formatted'] = self.format_datetime_indian(dt, app)

        data['receiver_ifsc'] = self.generate_ifsc(receiver_bank)
        data['payer_ifsc'] = self.generate_ifsc(payer_bank)
        data['receiver_account'] = self.generate_account_number(receiver_bank)
        data['payer_account'] = self.generate_account_number(payer_bank)
        return data


class _GPayModifier:
    app_name = 'Google Pay'
    data_style = 'gpay_dark'

    def __init__(self, html_template: Path):
        self.html_template = Path(html_template)
        self._is_light = 'light' in self.html_template.stem.lower()
        # Classic light receipt (gpay_light) keeps the long-form date
        # (`December 24, 2026 09:49 PM`) from datetime_formatted, unlike
        # the dark-layout light clone which uses the reference-style date.
        self._is_classic = self.html_template.stem.lower() == 'gpay_light'
        self.html_source = self.html_template.read_text(encoding='utf-8')
        self.soup: BeautifulSoup | None = None

    def reset(self) -> None:
        self.soup = BeautifulSoup(self.html_source, 'html.parser')

    def _set_class_text(self, class_name: str, text: str) -> None:
        if self.soup is None:
            return
        node = self.soup.select_one(f'.{class_name}')
        if node is not None:
            node.string = str(text)

    @staticmethod
    def _avatar_seed(name: str) -> str:
        parts = [p for p in str(name).strip().split() if p]
        if not parts:
            return 'U'
        if len(parts) == 1:
            return parts[0][:2].upper()
        return (parts[0][0] + parts[-1][0]).upper()

    def _set_avatar(self, name: str) -> None:
        if self.soup is None:
            return
        img = self.soup.select_one('.avatar_img, .avatar img')
        if img is None:
            return
        seed = self._avatar_seed(name)
        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" width="96" height="96">'
            '<circle cx="48" cy="48" r="48" fill="#8526b5"/>'
            '<text x="48" y="59" text-anchor="middle" font-family="Arial, sans-serif" '
            f'font-size="34" font-weight="600" fill="#ffffff">{seed}</text></svg>'
        )
        img['src'] = 'data:image/svg+xml;charset=utf-8,' + quote(svg, safe='')
        img['alt'] = seed
        img['width'] = '96'
        img['height'] = '96'

    def _fix_asset_urls(self) -> None:
        if self.soup is None:
            return
        base = self.html_template.parent.resolve()
        for img in self.soup.select('img[src]'):
            src = img.get('src', '')
            if not src or src.startswith(('http://', 'https://', 'data:', 'file:')):
                continue
            path = (base / src).resolve()
            if path.is_file():
                img['src'] = path.as_uri()

    @staticmethod
    def _find_logo_file(hints: tuple[str, ...]) -> Path | None:
        if not BANK_LOGO_DIR.is_dir():
            return None
        files = [f for f in BANK_LOGO_DIR.iterdir() if f.is_file()]
        for hint in hints:
            needle = hint.lower()
            for path in files:
                if needle in path.name.lower():
                    return path
        return None

    def _pick_light_bank(self) -> dict[str, Any] | None:
        available = []
        for bank in _LIGHT_BANK_LOGOS:
            path = self._find_logo_file(tuple(bank['hints']))
            if path is not None:
                available.append({**bank, 'path': path})
        return random.choice(available) if available else None

    @staticmethod
    def _generate_google_txn_id() -> str:
        alphabet = string.ascii_letters + string.digits
        return 'CI' + ''.join(secrets.choice(alphabet) for _ in range(10))

    @staticmethod
    def _apply_bank_clip(img, clip: tuple[float, float, float]) -> None:
        x, y, zoom = clip
        px = min(100.0, max(0.0, x + random.uniform(-4.5, 4.5)))
        py = min(100.0, max(0.0, y + random.uniform(-4.5, 4.5)))
        scale = min(2.9, max(1.08, zoom + random.uniform(-0.10, 0.14)))
        img['style'] = f'object-position:{px:.1f}% {py:.1f}%;transform:scale({scale:.2f})'

    def _set_light_bank(self, data: dict[str, Any]) -> None:
        if self.soup is None:
            return
        bank = self._pick_light_bank()
        if bank is None:
            return
        name, logo = bank['name'], self.soup.select_one('.bank-logo')
        img = self.soup.select_one('.bank-logo img')
        if logo is not None:
            logo['aria-label'] = f'{name} logo'
        if img is not None:
            img['src'] = bank['path'].as_uri()
            img['alt'] = name
            self._apply_bank_clip(img, bank['clip'])
        self._set_class_text('receiver_bank', name)
        from_bank = self.soup.select_one('.from_bank')
        if from_bank is not None:
            from_bank.string = name
        acct = self.soup.select_one('.bank-acct')
        if acct is not None:
            raw = str(data.get('receiver_account') or '')
            digits = ''.join(ch for ch in raw if ch.isdigit())
            last4 = digits[-4:] if len(digits) >= 4 else str(random.randint(1000, 9999))
            acct.string = f'XXXXXXXXXX{last4}'

    @staticmethod
    def _ref_datetime(data: dict[str, Any], comma: bool) -> str:
        '''Reference-style date: `3 July 2024, 12:48 pm` (light) or
        `13 April 2026 10:44 pm` (dark) — day without zero-pad, full
        month name, lowercase am/pm. Falls back to the pre-formatted
        string when no datetime object is present.'''
        dt = data.get('datetime')
        if dt is None:
            return str(data.get('datetime_formatted') or '')
        hour12 = dt.hour % 12 or 12
        ampm = 'am' if dt.hour < 12 else 'pm'
        sep = ', ' if comma else ' '
        return (f'{dt.day} {dt.strftime("%B")} {dt.year}{sep}'
                f'{hour12}:{dt.minute:02d} {ampm}')

    def modify(self, data: dict[str, Any]) -> str:
        self.reset()
        amount = int(data['amount'])
        amount_text = f'{amount:,}.00'
        if self._is_light:
            if self.soup and self.soup.select_one('.rupee'):
                self._set_class_text('amount', amount_text)
            else:
                self._set_class_text('amount', f'₹{amount_text}')
            self._set_class_text('receiver_name', data['receiver_name'])
            self._set_class_text('receiver_upi', data['receiver_upi'])
            self._set_class_text(
                'datetime_formatted',
                str(data.get('datetime_formatted') or '')
                if self._is_classic else self._ref_datetime(data, comma=True))
            self._set_class_text('utr', data['utr'])
            self._set_class_text('google_txn_id', self._generate_google_txn_id())
            self._set_avatar(data['receiver_name'])
            self._set_light_bank(data)
            self._fix_asset_urls()
        else:
            self._set_class_text('amount', f'₹{amount_text}')
            self._set_class_text('receiver_name', data['receiver_name'])
            self._set_class_text('receiver_upi', data['receiver_upi'])
            self._set_class_text('datetime_formatted',
                                 self._ref_datetime(data, comma=False))
            self._set_class_text('utr', data['utr'])
        return self.soup.decode(formatter='html') if self.soup else ''


class _SliceModifier:
    app_name = 'slice'
    data_style = 'slice'

    def __init__(self, html_template: Path):
        self.html_template = Path(html_template)
        self.html_source = self.html_template.read_text(encoding='utf-8')
        self.soup: BeautifulSoup | None = None

    def reset(self) -> None:
        self.soup = BeautifulSoup(self.html_source, 'html.parser')

    def _set_class_text(self, class_name: str, text: str) -> None:
        if self.soup is None:
            return
        node = self.soup.select_one(f'.{class_name}')
        if node is not None:
            node.string = str(text)

    def _fix_asset_urls(self) -> None:
        if self.soup is None:
            return
        base = self.html_template.parent.resolve()
        for img in self.soup.select('img[src]'):
            src = img.get('src', '')
            if not src or src.startswith(('http://', 'https://', 'data:', 'file:')):
                continue
            path = (base / src).resolve()
            if path.is_file():
                img['src'] = path.as_uri()

    def modify(self, data: dict[str, Any]) -> str:
        self.reset()
        amount = int(data['amount'])
        self._set_class_text('amount', f'₹{amount:,}')
        self._set_class_text('receiver_name', f"To {data['receiver_name']}")
        self._set_class_text('receiver_upi', data['receiver_upi'])
        self._set_class_text('datetime_formatted', data['datetime_formatted'])
        self._set_class_text('payer_name', 'From slice savings')
        payer_tail = str(data.get('payer_account', '') or data.get('payer_upi', ''))
        digits = ''.join(ch for ch in payer_tail if ch.isdigit())
        masked = f'xx{digits[-4:]}' if len(digits) >= 4 else payer_tail
        self._set_class_text('payer_upi', masked)
        rrn = data.get('rrn') or data.get('utr')
        self._set_class_text('utr', f'RRN: {rrn}')
        self._fix_asset_urls()
        return self.soup.decode(formatter='html') if self.soup else ''


class _PopModifier:
    app_name = 'pop'
    data_style = 'pop'

    def __init__(self, html_template: Path):
        self.html_template = Path(html_template)
        self.html_source = self.html_template.read_text(encoding='utf-8')
        self.soup: BeautifulSoup | None = None

    def reset(self) -> None:
        self.soup = BeautifulSoup(self.html_source, 'html.parser')

    def _set_class_text(self, class_name: str, text: str) -> None:
        if self.soup is None:
            return
        node = self.soup.select_one(f'.{class_name}')
        if node is not None:
            node.string = str(text)

    def _fix_asset_urls(self) -> None:
        if self.soup is None:
            return
        base = self.html_template.parent.resolve()
        for img in self.soup.select('img[src]'):
            src = img.get('src', '')
            if not src or src.startswith(('http://', 'https://', 'data:', 'file:')):
                continue
            path = (base / src).resolve()
            if path.is_file():
                img['src'] = path.as_uri()

    @staticmethod
    def _initials(name: str) -> str:
        parts = [p for p in str(name).strip().split() if p]
        if not parts:
            return 'U'
        if len(parts) == 1:
            return parts[0][:2].upper()
        return (parts[0][0] + parts[-1][0]).upper()

    @staticmethod
    def _ref_datetime(data: dict[str, Any]) -> str:
        '''Reference style: `Mon, 03 Aug 2026 • 5:43 PM`.'''
        dt = data.get('datetime')
        if dt is None:
            return str(data.get('datetime_formatted') or '')
        hour12 = dt.hour % 12 or 12
        ampm = 'AM' if dt.hour < 12 else 'PM'
        return (f"{dt.strftime('%a')}, {dt.day:02d} {dt.strftime('%b')} "
                f"{dt.year} • {hour12}:{dt.minute:02d} {ampm}")

    def modify(self, data: dict[str, Any]) -> str:
        self.reset()
        amount = int(data['amount'])
        self._set_class_text('amount', f'₹{amount:,}')
        self._set_class_text('receiver_name', data['receiver_name'])
        self._set_class_text('avatar_initials',
                             self._initials(str(data['receiver_name'])))
        self._set_class_text('receiver_upi', data['receiver_upi'])
        self._set_class_text('utr', data['utr'])
        self._set_class_text('datetime_formatted', self._ref_datetime(data))
        self._fix_asset_urls()
        return self.soup.decode(formatter='html') if self.soup else ''


class _NaviModifier:
    app_name = 'navi'
    data_style = 'navi'

    def __init__(self, html_template: Path):
        self.html_template = Path(html_template)
        self.html_source = self.html_template.read_text(encoding='utf-8')
        self.soup: BeautifulSoup | None = None

    def reset(self) -> None:
        self.soup = BeautifulSoup(self.html_source, 'html.parser')

    def _set_class_text(self, class_name: str, text: str) -> None:
        if self.soup is None:
            return
        node = self.soup.select_one(f'.{class_name}')
        if node is not None:
            node.string = str(text)

    def _fix_asset_urls(self) -> None:
        if self.soup is None:
            return
        base = self.html_template.parent.resolve()
        for img in self.soup.select('img[src]'):
            src = img.get('src', '')
            if not src or src.startswith(('http://', 'https://', 'data:', 'file:')):
                continue
            path = (base / src).resolve()
            if path.is_file():
                img['src'] = path.as_uri()

    @staticmethod
    def _navi_datetime(data: dict[str, Any]) -> str:
        '''Reference style: `1 Sep 2025, 9:31 PM` (day without zero-pad).'''
        dt = data.get('datetime')
        if dt is None:
            return str(data.get('datetime_formatted') or '')
        hour12 = dt.hour % 12 or 12
        ampm = 'AM' if dt.hour < 12 else 'PM'
        return (f"{dt.day} {dt.strftime('%b %Y')}, "
                f"{hour12}:{dt.minute:02d} {ampm}")

    def modify(self, data: dict[str, Any]) -> str:
        self.reset()
        amount = int(data['amount'])
        self._set_class_text('amount', f'₹{amount:,}')
        self._set_class_text('receiver_name', data['receiver_name'])
        self._set_class_text('receiver_upi', data['receiver_upi'])
        self._set_class_text('payer_name', data['payer_name'])
        self._set_class_text('utr', data['utr'])
        self._set_class_text('datetime_formatted', self._navi_datetime(data))
        self._fix_asset_urls()
        return self.soup.decode(formatter='html') if self.soup else ''


class _PhonePeModifier:
    app_name = 'phonepe'
    data_style = 'phonepe'

    def __init__(self, html_template: Path):
        self.html_template = Path(html_template)
        self.html_source = self.html_template.read_text(encoding='utf-8')
        self.soup: BeautifulSoup | None = None

    def reset(self) -> None:
        self.soup = BeautifulSoup(self.html_source, 'html.parser')

    def _set_class_text(self, class_name: str, text: str) -> None:
        if self.soup is None:
            return
        node = self.soup.select_one(f'.{class_name}')
        if node is not None:
            node.string = str(text)

    def _set_class_text_all(self, class_name: str, text: str) -> None:
        if self.soup is None:
            return
        for node in self.soup.select(f'.{class_name}'):
            node.string = str(text)

    def _fix_asset_urls(self) -> None:
        if self.soup is None:
            return
        base = self.html_template.parent.resolve()
        for img in self.soup.select('img[src]'):
            src = img.get('src', '')
            if not src or src.startswith(('http://', 'https://', 'data:', 'file:')):
                continue
            path = (base / src).resolve()
            if path.is_file():
                img['src'] = path.as_uri()

    @staticmethod
    def _initials(name: str) -> str:
        parts = [p for p in str(name).strip().split() if p]
        if not parts:
            return 'U'
        if len(parts) == 1:
            return parts[0][:2].upper()
        return (parts[0][0] + parts[-1][0]).upper()

    @staticmethod
    def _phonepe_datetime(data: dict[str, Any]) -> str:
        '''Reference style: `01:34 PM on 02 Dec 2026`.'''
        dt = data.get('datetime')
        if dt is None:
            return str(data.get('datetime_formatted') or '')
        return dt.strftime('%I:%M %p on %d %b %Y')

    @staticmethod
    def _phonepe_txn_id(data: dict[str, Any]) -> str:
        '''PhonePe-style id: `T` + `YYMMDDHHMMSS` + 10 digits (22 digits).'''
        dt = data.get('datetime')
        tail = ''.join(secrets.choice(string.digits) for _ in range(10))
        if dt is None:
            digits = ''.join(secrets.choice(string.digits) for _ in range(22))
            return f'T{digits}'
        return f"T{dt.strftime('%y%m%d%H%M%S')}{tail}"

    def _set_debit_bank(self) -> None:
        if self.soup is None:
            return
        img = self.soup.select_one('.debit-logo-img')
        if img is None:
            return
        available = []
        for bank in _LIGHT_BANK_LOGOS:
            path = _GPayModifier._find_logo_file(tuple(bank['hints']))
            if path is not None:
                available.append((bank, path))
        if not available:
            return
        bank, path = random.choice(available)
        img['src'] = path.as_uri()
        img['alt'] = str(bank['name'])

    def modify(self, data: dict[str, Any]) -> str:
        self.reset()
        amount = int(data['amount'])
        self._set_class_text_all('amount', f'₹{amount:,}')
        self._set_class_text('receiver_name',
                             str(data['receiver_name']).upper())
        self._set_class_text('avatar_initials',
                             self._initials(str(data['receiver_name'])))
        self._set_class_text('receiver_upi', data['receiver_upi'])
        self._set_class_text('datetime_formatted',
                             self._phonepe_datetime(data))
        self._set_class_text('phonepe_txn_id', self._phonepe_txn_id(data))
        tail = ''.join(ch for ch in str(data.get('payer_account') or '')
                       if ch.isdigit())
        last4 = tail[-4:] if len(tail) >= 4 else str(random.randint(1000, 9999))
        self._set_class_text('debit_acct', f'XXXX{last4}')
        self._set_class_text('utr', data['utr'])
        self._set_debit_bank()
        self._fix_asset_urls()
        return self.soup.decode(formatter='html') if self.soup else ''


def _pick_modifier(template_path: Path):
    haystack = f'{template_path.stem} {template_path.parent.name}'.lower()
    if 'slice' in haystack:
        return _SliceModifier(template_path)
    if 'pop' in haystack:
        return _PopModifier(template_path)
    if 'navi' in haystack:
        return _NaviModifier(template_path)
    if 'phonepe' in haystack:
        return _PhonePeModifier(template_path)
    return _GPayModifier(template_path)


def _snapshot_caption(template_path: Path, data: dict[str, Any]) -> str:
    amount = int(data['amount'])
    haystack = f'{template_path.stem} {template_path.parent.name}'.lower()
    if 'slice' in haystack:
        return f'slice · ₹{amount:,}'
    if 'pop' in haystack:
        return f'pop · ₹{amount:,}'
    if 'navi' in haystack:
        return f'Navi UPI · ₹{amount:,}'
    if 'phonepe' in haystack:
        return f'PhonePe · ₹{amount:,}'
    if 'gpay' in haystack or 'google' in haystack:
        return f'Google Pay · ₹{amount:,}.00'
    return f"{data.get('receiver_bank', 'Payment')} · ₹{amount:,}"


def _template_meta(path: Path) -> dict[str, Any]:
    rel = path.relative_to(TEMPLATES_DIR).as_posix()
    stem = path.stem.lower()
    app, label = 'Payment', path.stem.replace('_', ' ').title()
    if 'gpay' in stem or 'google' in stem:
        app = 'Google Pay'
        if 'dark_light' in stem:
            label = 'Google Pay · Light'
        elif 'light' in stem:
            label = 'Google Pay · Light (Classic)'
        else:
            label = 'Google Pay · Dark'
    elif 'slice' in stem:
        app = 'Slice'
        label = 'Slice'
    elif 'pop' in stem:
        app = 'Pop'
        label = 'Pop'
    elif 'navi' in stem:
        app = 'Navi'
        label = 'Navi UPI'
    elif 'phonepe' in stem:
        app = 'PhonePe'
        label = 'PhonePe'
    return {
        'id': rel[:-5] if rel.endswith('.html') else rel,
        'path': rel,
        'name': path.stem,
        'app': app,
        'label': label,
    }


def list_templates() -> list[dict[str, Any]]:
    if not TEMPLATES_DIR.is_dir():
        return []
    return [_template_meta(p) for p in sorted(TEMPLATES_DIR.rglob('*.html'))]


def resolve_template(template_id: str | None = None) -> dict[str, Any]:
    templates = list_templates()
    if not templates:
        raise RuntimeError('No payment screenshot templates were found')
    if not template_id:
        return random.choice(templates)
    wanted = str(template_id).strip().lower()
    for meta in templates:
        if wanted in {meta['id'].lower(), meta['path'].lower(),
                      meta['name'].lower(), meta['app'].lower()}:
            return meta
    raise ValueError('Unknown payment screenshot template')


def batch_template_order(templates: list[dict[str, Any]],
                         limit: int = 0) -> list[dict[str, Any]]:
    '''Order templates for a batch run.

    limit <= 0: every template once (shuffled).
    limit > 0: exactly `limit` entries, repeating shuffled templates when the
    limit exceeds the template count, so callers generate a fresh receipt for
    every entry in the returned list.'''
    pool = list(templates or [])
    if not pool:
        return []
    try:
        count = int(limit)
    except (TypeError, ValueError):
        count = 0
    if count <= 0:
        random.shuffle(pool)
        return pool
    order: list[dict[str, Any]] = []
    while len(order) < count:
        round_pool = list(pool)
        random.shuffle(round_pool)
        order.extend(round_pool)
    return order[:count]


def _clean_mode(value, field: str, choices: tuple[str, ...], fallback: str) -> str:
    text = str(value if value is not None else fallback).strip().lower()
    if text not in choices:
        raise ValueError(f'{field} must be one of: {", ".join(choices)}')
    return text


def normalize_config(data: dict[str, Any], base: dict[str, Any] | None = None) -> dict[str, Any]:
    '''Validate and normalize a partial/full configuration update.'''
    cfg = {**DEFAULT_CONFIG, **(base or {})}
    for key, value in (data or {}).items():
        if key in DEFAULT_CONFIG:
            cfg[key] = value

    cfg['sending_mode'] = _clean_mode(
        cfg.get('sending_mode'), 'sending_mode', ('batch', 'continuous'), 'batch')
    cfg['receiver_mode'] = _clean_mode(
        cfg.get('receiver_mode'), 'receiver_mode', ('random', 'custom'), 'random')
    cfg['receiver_upi_mode'] = _clean_mode(
        cfg.get('receiver_upi_mode'), 'receiver_upi_mode', ('random', 'custom'), 'random')
    cfg['payer_mode'] = _clean_mode(
        cfg.get('payer_mode'), 'payer_mode', ('random', 'custom'), 'random')
    cfg['utr_mode'] = _clean_mode(
        cfg.get('utr_mode'), 'utr_mode', ('random', 'custom'), 'random')
    cfg['datetime_mode'] = _clean_mode(
        cfg.get('datetime_mode'), 'datetime_mode', ('random', 'custom'), 'random')
    cfg['amount_rounding'] = _clean_mode(
        cfg.get('amount_rounding'), 'amount_rounding', ('thousands', 'hundreds'), 'thousands')

    for key in ('custom_receiver_name', 'custom_receiver_upi',
                'custom_payer_name', 'custom_utr', 'custom_datetime',
                'banks_to_include', 'target_chat_id'):
        cfg[key] = str(cfg.get(key) or '').strip()

    try:
        delay = int(cfg.get('delay_between_receipts'))
    except (TypeError, ValueError):
        raise ValueError('delay_between_receipts must be a whole number of seconds')
    if delay < 0 or delay > 3600:
        raise ValueError('delay_between_receipts must be between 0 and 3600 seconds')
    cfg['delay_between_receipts'] = delay

    try:
        batch_limit = int(cfg.get('batch_limit'))
    except (TypeError, ValueError):
        raise ValueError('batch_limit must be a whole number')
    if batch_limit < 0 or batch_limit > 100:
        raise ValueError('batch_limit must be between 0 and 100 (0 = all templates)')
    cfg['batch_limit'] = batch_limit

    try:
        amount_min = int(cfg.get('amount_min'))
        amount_max = int(cfg.get('amount_max'))
    except (TypeError, ValueError):
        raise ValueError('amount_min and amount_max must be whole numbers')
    if amount_min <= 0 or amount_max <= 0 or amount_min > amount_max:
        raise ValueError('amount range must be positive with min <= max')
    cfg['amount_min'] = amount_min
    cfg['amount_max'] = amount_max

    raw_amount = cfg.get('custom_amount')
    if raw_amount is None or str(raw_amount).strip() == '':
        cfg['custom_amount'] = None
    else:
        try:
            custom_amount = int(raw_amount)
        except (TypeError, ValueError):
            raise ValueError('custom_amount must be a positive whole number')
        if custom_amount <= 0:
            raise ValueError('custom_amount must be greater than zero')
        cfg['custom_amount'] = custom_amount

    try:
        realism = int(cfg.get('data_realism_level'))
    except (TypeError, ValueError):
        raise ValueError('data_realism_level must be a number from 1 to 5')
    if realism < 1 or realism > 5:
        raise ValueError('data_realism_level must be between 1 and 5')
    cfg['data_realism_level'] = realism

    if cfg['receiver_mode'] == 'custom' and not cfg['custom_receiver_name']:
        raise ValueError('Receiver name is required in custom receiver mode')
    if cfg['receiver_upi_mode'] == 'custom' and not cfg['custom_receiver_upi']:
        raise ValueError('Receiver UPI is required in custom UPI mode')
    if cfg['payer_mode'] == 'custom' and not cfg['custom_payer_name']:
        raise ValueError('Payer name is required in custom payer mode')

    if cfg['utr_mode'] == 'custom':
        digits = ''.join(ch for ch in cfg['custom_utr'] if ch.isdigit())
        if len(digits) != 12:
            raise ValueError('Custom UTR must be exactly 12 digits')
        cfg['custom_utr'] = digits

    if cfg['datetime_mode'] == 'custom':
        raw_dt = cfg['custom_datetime'].replace('T', ' ')
        parsed = None
        for fmt in ('%Y-%m-%d %H:%M:%S', '%Y-%m-%d %H:%M'):
            try:
                parsed = datetime.strptime(raw_dt[:19], fmt)
                break
            except ValueError:
                continue
        if parsed is None:
            try:
                parsed = datetime.fromisoformat(cfg['custom_datetime'])
            except ValueError:
                parsed = None
        if parsed is None:
            raise ValueError('Custom date/time must look like YYYY-MM-DD HH:MM')
        cfg['custom_datetime'] = parsed.isoformat(timespec='minutes')

    if cfg['target_chat_id']:
        target = cfg['target_chat_id']
        if not (target.startswith('@') or target.lstrip('-').isdigit()):
            raise ValueError('Target chat ID must be numeric or an @username')
    return cfg


def _sniff_overlay_type(raw: bytes) -> str:
    if raw.startswith(b'\x89PNG\r\n\x1a\n'):
        return 'image/png'
    if raw.startswith(b'\xff\xd8\xff'):
        return 'image/jpeg'
    if raw[:4] == b'RIFF' and raw[8:12] == b'WEBP':
        return 'image/webp'
    if raw[:6] in (b'GIF87a', b'GIF89a'):
        return 'image/gif'
    return ''


def decode_overlay_upload(data, filename: str | None = None) -> tuple[bytes, str, str]:
    '''Decode an uploaded overlay image (base64 or data URL). Returns
    (raw_bytes, content_type, safe_filename). Raises ValueError on bad input.'''
    text = str(data or '').strip()
    if not text:
        raise ValueError('Choose an overlay image first')
    payload = text.split(',', 1)[1] if text.startswith('data:') and ',' in text else text
    try:
        raw = base64.b64decode(payload, validate=True)
    except (ValueError, TypeError):
        raise ValueError('Overlay image could not be read') from None
    if not raw:
        raise ValueError('Overlay image is empty')
    if len(raw) > MAX_OVERLAY_BYTES:
        raise ValueError(
            f'Overlay image is too large (max {MAX_OVERLAY_BYTES // 1024 // 1024} MB)')
    content_type = _sniff_overlay_type(raw)
    if not content_type:
        raise ValueError('Overlay must be a PNG, JPEG, WEBP or GIF image')
    extensions = {'image/png': '.png', 'image/jpeg': '.jpg',
                  'image/webp': '.webp', 'image/gif': '.gif'}
    base = Path(str(filename or '')).name.strip()
    base = ''.join(ch for ch in base if ch.isprintable() and ch not in '/\\')[:80]
    if not base:
        base = 'overlay'
    ext = extensions[content_type]
    if not base.lower().endswith(ext):
        base = (Path(base).stem or 'overlay') + ext
    return raw, content_type, base


def default_overlay_state() -> dict[str, Any]:
    if RECEIPT_OVERLAY_IMAGE.is_file():
        stat = RECEIPT_OVERLAY_IMAGE.stat()
        return {
            'mode': 'default',
            'enabled': True,
            'filename': RECEIPT_OVERLAY_IMAGE.name,
            'content_type': 'image/webp',
            'size': stat.st_size,
            'version': f'default-{stat.st_mtime_ns}',
        }
    return {'mode': 'removed', 'enabled': False, 'filename': '',
            'content_type': '', 'size': 0, 'version': ''}


def _overlay_public(state: dict[str, Any]) -> dict[str, Any]:
    out = dict(state)
    version = str(out.get('version') or '0')
    out['preview_url'] = (
        f'/api/payment-screenshot/overlay?v={quote(version, safe="")}'
        if out.get('enabled') else '')
    return out


# Captures run in parallel up to this many pages at once (batch
# generation was fully sequential before: ~1.6s per receipt, mostly
# page-load wait that overlaps perfectly across images).
CAPTURE_CONCURRENCY = 3


def _cgroup_memory_limit_bytes() -> int | None:
    '''Container memory limit from cgroup v2/v1 files (None if absent).'''
    for candidate in ('/sys/fs/cgroup/memory.max',
                      '/sys/fs/cgroup/memory/memory.limit_in_bytes'):
        try:
            raw = Path(candidate).read_text(encoding='utf-8').strip()
        except Exception:
            continue
        if raw and raw != 'max':
            try:
                value = int(raw)
            except ValueError:
                continue
            if 0 < value < (1 << 62):
                return value
    return None


def default_capture_concurrency() -> int:
    '''Parallel capture pages, adapted to available RAM.

    Each Chromium page/context costs ~150-250 MB; on Render's free
    tier (512 MB) three parallel captures OOM-killed the process
    mid-broadcast (gateway 502, server restart). Small-memory hosts
    therefore stay sequential (stable), bigger hosts parallelize.
    Override with SIRCHATALOT_CAPTURE_CONCURRENCY=1..6.'''
    raw = os.environ.get('SIRCHATALOT_CAPTURE_CONCURRENCY', '').strip()
    if raw:
        try:
            return max(1, min(6, int(raw)))
        except (TypeError, ValueError):
            pass
    # Prefer the cgroup memory limit: sysconf reports the HOST's RAM
    # inside containers (e.g. Render free reports the host, not the
    # 512MB cgroup cap), which silently disabled the low-RAM path.
    total_bytes = _cgroup_memory_limit_bytes()
    if not total_bytes:
        try:
            total_bytes = (os.sysconf('SC_PAGE_SIZE')
                           * os.sysconf('SC_PHYS_PAGES'))
        except (ValueError, OSError, AttributeError):
            return CAPTURE_CONCURRENCY
    gib = total_bytes / (1024 ** 3)
    if gib < 1.5:
        return 1
    if gib < 3.0:
        return 2
    return CAPTURE_CONCURRENCY


class SnapshotEngine:
    '''Headless Chromium capture of rendered receipt HTML as phone screenshots.

    Each capture gets its own browser context/page (closed afterwards),
    bounded by a semaphore, so batch generation can overlap captures
    instead of queueing behind one shared page.'''

    # Reuse the browser across captures (the original, proven pattern:
    # one browser, a fresh context per capture). Relaunching Chromium
    # for EVERY image on a 0.15-CPU free instance was slower AND leaked
    # child processes until the instance OOM-died mid-batch. The browser
    # is recycled only after this many captures (or after a capture
    # failure) to bound any slow renderer leak.
    BROWSER_RECYCLE_AFTER_CAPTURES = 25

    def __init__(self, db=None):
        self.db = db
        self._semaphore = None
        self._launch_lock = None
        self._playwright = None
        self._browser = None
        self._captures_since_launch = 0
        self._tmpdir = Path(tempfile.mkdtemp(prefix='sirchatalot-payment-'))

    def _capture_semaphore(self) -> asyncio.Semaphore:
        if self._semaphore is None:
            self._semaphore = asyncio.Semaphore(
                default_capture_concurrency())
        return self._semaphore

    def _device_options(self, template_path=None) -> dict[str, Any]:
        # Locked-size templates (Navi/PhonePe) always capture at their
        # actual fixed size — never the random device pool.
        fixed = fixed_viewport_for_template(template_path) \
            if template_path is not None else None
        if fixed is not None:
            return {
                'viewport': fixed,
                'device_scale_factor': 2,
                'is_mobile': True,
                'has_touch': True,
            }
        if self._playwright is not None:
            pool = [n for n in MOBILE_PLAYWRIGHT_DEVICES
                    if n in getattr(self._playwright, 'devices', {})]
            if pool:
                return dict(self._playwright.devices[random.choice(pool)])
        return {
            'viewport': dict(random.choice(MOBILE_VIEWPORTS)),
            'device_scale_factor': 2,
            'is_mobile': True,
            'has_touch': True,
        }

    async def _ensure_browser(self) -> None:
        if self._browser is not None:
            return
        if self._launch_lock is None:
            self._launch_lock = asyncio.Lock()
        async with self._launch_lock:
            if self._browser is not None:
                return
            await self._launch_browser()

    async def _launch_browser(self) -> None:
        # Playwright driver is started once and reused across browser
        # recycles (low-RAM hosts close the browser after each capture
        # to release Chromium memory, then relaunch here).
        if self._playwright is None:
            try:
                from playwright.async_api import async_playwright
            except ImportError as exc:
                raise RuntimeError(
                    'Playwright is not installed. Run: pip install playwright && '
                    'python -m playwright install chromium') from exc
            self._playwright = await async_playwright().start()
        try:
            launch_args = [
                '--no-sandbox',
                '--disable-setuid-sandbox',
                '--disable-dev-shm-usage',
                '--disable-accelerated-2d-canvas',
                '--disable-gpu',
                '--allow-file-access-from-files',
                # Small-instance (512 MB) memory diet: no extensions/
                # background networking/audio, capped renderer JS heap.
                '--disable-extensions',
                '--disable-background-networking',
                '--mute-audio',
                '--no-first-run',
                '--js-flags=--max-old-space-size=128',
            ]
            if default_capture_concurrency() <= 1:
                # Single-process Chromium on tiny instances: one process
                # total instead of browser+renderer+GPU processes, which
                # is the difference between fitting and OOM-dying there.
                # Pages are simple local static HTML, so the stability
                # trade-off is acceptable (and the browser is torn down
                # after every capture on these hosts anyway).
                launch_args += ['--single-process', '--no-zygote']
            self._browser = await self._playwright.chromium.launch(
                headless=True,
                timeout=120_000,
                args=launch_args,
            )
        except Exception as exc:
            await self._playwright.stop()
            self._playwright = None
            raise RuntimeError(
                'Could not launch Chromium for payment screenshots. Run: '
                'python -m playwright install chromium') from exc

    async def _new_mobile_context(self, template_path=None):
        '''Fresh context+page for ONE capture (caller closes both).'''
        opts = self._device_options(template_path)
        viewport = opts.get('viewport') or MOBILE_SCREENSHOT_VIEWPORT
        context = await self._browser.new_context(
            viewport=viewport,
            device_scale_factor=opts.get('device_scale_factor', 2),
            is_mobile=opts.get('is_mobile', True),
            has_touch=opts.get('has_touch', True),
            user_agent=opts.get('user_agent'),
        )
        page = await context.new_page()
        return context, page

    async def _inject_receipt_stamp(self, page, src: str | None) -> None:
        if page is None or not src:
            return
        rot = random.uniform(-22, 22)
        # Stamp at 2x size, scaled to THIS phone's screen width so every
        # template/device gets the same proportional stamp (the receipt
        # capture size itself is unchanged).
        try:
            viewport = page.viewport_size or {}
        except Exception:
            viewport = {}
        size = stamp_size_for_viewport(int(viewport.get('width') or 0))
        jitter_x, jitter_y = random.randint(-6, 6), random.randint(-4, 4)
        await page.evaluate(
            '''(opts) => {
              const { src, rot, size, jitterX, jitterY } = opts;
              // Anchor to the whole UPI transaction line (label + number)
              // so the stamp sits over that line, not just the digits.
              const node = document.querySelector('.utr-line') ||
                document.querySelector('.utr');
              let anchorTop = window.innerHeight * 0.80;
              let anchorLeft = window.innerWidth * 0.5;
              if (node) {
                const r = node.getBoundingClientRect();
                if (r.width > 0 && r.height > 0) {
                  anchorTop = r.top + r.height / 2 + 8 + jitterY;
                  anchorLeft = r.left + r.width / 2 + jitterX;
                }
              }
              // Keep the whole (rotated) stamp inside the phone screen:
              // clamp its center so no corner spills off any edge.
              const halfDiag = size * 0.62 + 4;
              anchorLeft = Math.min(Math.max(anchorLeft, halfDiag),
                Math.max(halfDiag, window.innerWidth - halfDiag));
              anchorTop = Math.min(Math.max(anchorTop, halfDiag),
                Math.max(halfDiag, window.innerHeight - halfDiag));
              const wrap = document.createElement('div');
              wrap.id = 'receipt-stamp-overlay';
              wrap.style.cssText = [
                'position:fixed', 'top:' + anchorTop + 'px',
                'left:' + anchorLeft + 'px', 'width:0', 'height:0',
                'margin:0', 'padding:0', 'border:0', 'overflow:visible',
                'z-index:2147483647', 'pointer-events:none', 'isolation:isolate'
              ].join(';');
              const img = document.createElement('img');
              img.src = src;
              img.alt = '';
              img.style.cssText = [
                'position:absolute', 'top:' + (-size / 2) + 'px',
                'left:' + (-size / 2) + 'px', 'width:' + size + 'px',
                'height:' + size + 'px', 'max-width:' + size + 'px',
                'max-height:' + size + 'px', 'object-fit:contain',
                'display:block',
                'margin:0', 'padding:0', 'border:0',
                'transform:rotate(' + rot + 'deg)',
                'transform-origin:center center', 'opacity:1'
              ].join(';');
              wrap.appendChild(img);
              document.body.appendChild(wrap);
            }''',
            {'src': src, 'rot': rot, 'size': size,
             'jitterX': jitter_x, 'jitterY': jitter_y},
        )
        try:
            await page.wait_for_function(
                "() => { const img = document.querySelector('#receipt-stamp-overlay img');"
                ' return img && img.complete && img.naturalWidth > 0; }',
                timeout=3000,
            )
        except Exception:
            await page.wait_for_timeout(150)

    async def capture(self, rendered_html: str, template_path: Path,
                      overlay: dict[str, Any] | None = None) -> bytes:
        '''Capture one receipt. On low-memory hosts (concurrency 1) the
        capture runs in a short-lived subprocess (capture_worker) so
        Chromium/driver memory spikes — and any OOM kill — hit only the
        subprocess, never the parent bot process; each image starts
        with a clean slate. Slow, but bounded and reliable.'''
        if default_capture_concurrency() <= 1 \
                and os.environ.get('SIRCHATALOT_CAPTURE_SUBPROCESS',
                                   '1') != '0':
            async with self._capture_semaphore():
                return await self._capture_subprocess(
                    rendered_html, template_path, overlay)
        return await self._capture_inprocess(
            rendered_html, template_path, overlay)

    async def _capture_subprocess(self, rendered_html: str,
                                  template_path: Path,
                                  overlay: dict[str, Any] | None) -> bytes:
        # Diagnostic: persist RSS trend to Mongo meta so it survives an
        # OOM restart (in-memory logs do not). Key: debug_capture_rss.
        async def _record_rss(tag: str, extra: str = '') -> None:
            if self.db is None:
                return
            try:
                import time as _time
                rss = -1
                try:
                    for line in Path('/proc/self/status').read_text(
                            encoding='utf-8').splitlines():
                        if line.startswith('VmRSS:'):
                            rss = int(line.split()[1]) // 1024
                except Exception:
                    pass
                raw = await self.db.get_meta('debug_capture_rss')
                records = json.loads(raw) if raw else []
                records.append({'ts': _time.time(), 'tag': tag,
                                'parent_rss_mb': rss, 'extra': extra})
                await self.db.set_meta(
                    'debug_capture_rss',
                    json.dumps(records[-30:]))
            except Exception:
                pass

        await _record_rss('spawn')
        workdir = Path(tempfile.mkdtemp(prefix='capture-',
                                        dir=self._tmpdir))
        try:
            html_file = workdir / 'render.html'
            html_file.write_text(rendered_html, encoding='utf-8')
            out_file = workdir / 'out.jpg'
            cmd = [sys.executable, '-m', 'sirchatalot.capture_worker',
                   '--html-file', str(html_file),
                   '--template', str(template_path),
                   '--out', str(out_file)]
            if overlay and overlay.get('raw'):
                raw_file = workdir / 'overlay.bin'
                raw_file.write_bytes(overlay['raw'])
                meta = {k: overlay.get(k) for k in
                        ('mode', 'content_type', 'filename', 'size',
                         'version', 'enabled')
                        if overlay.get(k) is not None}
                meta_file = workdir / 'overlay.json'
                meta_file.write_text(json.dumps(meta), encoding='utf-8')
                cmd += ['--overlay-raw', str(raw_file),
                        '--overlay-meta', str(meta_file)]
            kwargs: dict[str, Any] = {}
            if os.name == 'nt':
                kwargs['creationflags'] = getattr(
                    subprocess, 'CREATE_NO_WINDOW', 0)
            def _parent_rss_mb() -> int:
                try:
                    for line in Path('/proc/self/status').read_text(
                            encoding='utf-8').splitlines():
                        if line.startswith('VmRSS:'):
                            return int(line.split()[1]) // 1024
                except Exception:
                    pass
                return -1

            logger.warning('MEMORY capture spawn: parent RSS %s MB',
                           _parent_rss_mb())
            proc = await asyncio.create_subprocess_exec(
                *cmd, stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE, **kwargs)
            try:
                _stdout, stderr = await asyncio.wait_for(
                    proc.communicate(), timeout=240)
                logger.warning(
                    'MEMORY capture done (rc=%s): parent RSS %s MB; %s',
                    proc.returncode, _parent_rss_mb(),
                    (stderr or b'').decode('utf-8', 'replace').strip()[-200:])
            except asyncio.TimeoutError:
                proc.kill()
                raise RuntimeError('capture subprocess timed out')
            if proc.returncode != 0:
                detail = (stderr or b'').decode('utf-8', 'replace')
                await _record_rss('failed',
                                  f'rc={proc.returncode} {detail[-200:]}')
                raise RuntimeError(
                    f'capture subprocess failed ({proc.returncode}): '
                    f'{detail[-600:]}')
            await _record_rss(
                'done', (stderr or b'').decode('utf-8', 'replace').strip())
            return out_file.read_bytes()
        finally:
            shutil.rmtree(workdir, ignore_errors=True)

    async def _capture_inprocess(self, rendered_html: str, template_path: Path,
                      overlay: dict[str, Any] | None = None) -> bytes:
        '''Render HTML next to its template (so relative assets resolve) and return JPEG bytes.

        Speed notes (profiled): the old `networkidle` wait cost a flat
        ~0.5s per receipt on top of load (the fonts/images wait below
        already covers readiness), the PNG screenshot+decode+re-encode
        round-trip cost ~0.3s, and one shared page serialized every
        capture. Now: no networkidle, direct JPEG screenshot (PIL only
        when the device frame exceeds the 1080x1920 cap), and up to
        CAPTURE_CONCURRENCY captures in parallel on separate pages.'''
        async with self._capture_semaphore():
            await self._ensure_browser()
            context, page = await self._new_mobile_context(template_path)
            temp_html = template_path.parent / f'._render_{uuid.uuid4().hex}.html'
            broken = False
            try:
                temp_html.write_text(rendered_html, encoding='utf-8')
                await page.goto(temp_html.resolve().as_uri(), wait_until='load')
                # Wait until every image is decoded and web fonts are ready so
                # the snapshot is taken only once the receipt is fully loaded
                # (no half-painted logo/coin/seal).
                try:
                    await page.evaluate(
                        '''async () => {
                          if (document.fonts && document.fonts.ready) {
                            await document.fonts.ready;
                          }
                          const images = Array.from(document.images || []);
                          await Promise.all(images.map((img) => {
                            if (img.complete && img.naturalWidth > 0) {
                              return img.decode ? img.decode().catch(() => {}) : Promise.resolve();
                            }
                            return new Promise((resolve) => {
                              img.addEventListener('load', resolve, { once: true });
                              img.addEventListener('error', resolve, { once: true });
                              setTimeout(resolve, 4000);
                            });
                          }));
                        }''',
                        timeout=6000,
                    )
                except Exception:
                    await page.wait_for_timeout(150)
                overlay_src = None
                if overlay and overlay.get('raw'):
                    if overlay.get('mode') == 'default' \
                            and RECEIPT_OVERLAY_IMAGE.is_file():
                        overlay_src = RECEIPT_OVERLAY_IMAGE.resolve().as_uri()
                    else:
                        encoded = base64.b64encode(overlay['raw']).decode('ascii')
                        overlay_src = (
                            f"data:{overlay.get('content_type') or 'image/png'};base64,{encoded}")
                await self._inject_receipt_stamp(page, overlay_src)
                data = await page.screenshot(
                    full_page=False, type='jpeg', quality=85)
                with Image.open(BytesIO(data)) as img:
                    if img.width <= 1080 and img.height <= 1920:
                        return data
                    if img.mode in ('RGBA', 'P'):
                        img = img.convert('RGB')
                    img.thumbnail((1080, 1920), Image.Resampling.LANCZOS)
                    buffer = BytesIO()
                    img.save(buffer, 'JPEG', quality=85, progressive=True)
                    return buffer.getvalue()
            except Exception:
                # A failed capture may mean a wedged renderer/browser:
                # recycle it below so the next image relaunches fresh
                # instead of every remaining image failing the same way.
                broken = True
                raise
            finally:
                temp_html.unlink(missing_ok=True)
                try:
                    await page.close()
                except Exception:
                    pass
                try:
                    await context.close()
                except Exception:
                    pass
                self._captures_since_launch += 1
                low_ram = default_capture_concurrency() <= 1
                if self._browser is not None and low_ram:
                    # Full teardown after EVERY capture on tiny hosts:
                    # browser close alone still leaked Chromium/driver
                    # memory across launches and OOM-killed the instance
                    # mid-batch (15-image broadcasts died ~4-6 captures
                    # in). Closing the Playwright driver too returns the
                    # memory to the OS; the next capture relaunches both
                    # (slow, but bounded and reliable).
                    try:
                        await self._browser.close()
                    except Exception:
                        pass
                    self._browser = None
                    if self._playwright is not None:
                        try:
                            await self._playwright.stop()
                        except Exception:
                            pass
                        self._playwright = None
                    self._captures_since_launch = 0
                elif self._browser is not None and (
                        broken
                        or self._captures_since_launch
                        >= self.BROWSER_RECYCLE_AFTER_CAPTURES):
                    try:
                        await self._browser.close()
                    except Exception:
                        pass
                    self._browser = None
                    self._captures_since_launch = 0

    async def close(self) -> None:
        try:
            if self._browser is not None:
                await self._browser.close()
        finally:
            if self._playwright is not None:
                await self._playwright.stop()
            self._browser = self._playwright = None
            self._semaphore = None
            self._launch_lock = None
            shutil.rmtree(self._tmpdir, ignore_errors=True)


class PaymentScreenshotService:
    def __init__(self, db):
        self.db = db
        self._engine: SnapshotEngine | None = None
        # Decoded overlay bytes cached briefly: generate() runs per
        # receipt, and re-decoding the multi-MB base64 overlay for every
        # image in a batch wasted memory spikes on small instances.
        self._overlay_cache: dict[str, Any] | None = None
        self._overlay_cached_at = 0.0

    def _invalidate_overlay_cache(self) -> None:
        self._overlay_cache = None
        self._overlay_cached_at = 0.0

    def _snapshot(self) -> SnapshotEngine:
        if self._engine is None:
            self._engine = SnapshotEngine(db=self.db)
        return self._engine

    async def get_config(self) -> dict[str, Any]:
        stored = await self.db.get_setting(CONFIG_KEY)
        return normalize_config(stored or {}, base={})

    async def save_config(self, data: dict[str, Any]) -> dict[str, Any]:
        current = await self.db.get_setting(CONFIG_KEY)
        cfg = normalize_config(data, base=current or {})
        await self.db.set_setting(CONFIG_KEY, cfg)
        return cfg

    async def overlay_state(self) -> dict[str, Any]:
        '''Public overlay metadata (no bytes) for the dashboard and polls.

        The dashboard polls this every few seconds while the payment
        section is open. The stored overlay is a multi-MB base64 blob,
        so read it LIGHT (exclude ``value.data``) — metadata + the
        stored byte ``size`` are enough here; never pull megabytes from
        Mongo just to report status.'''
        getter = getattr(self.db, 'get_setting_light', None)
        if getter is not None:
            stored = await getter(OVERLAY_SETTING_KEY,
                                  exclude=('value.data',))
        else:
            stored = await self.db.get_setting(OVERLAY_SETTING_KEY)
        if isinstance(stored, dict):
            if stored.get('removed'):
                return {'mode': 'removed', 'enabled': False, 'filename': '',
                        'content_type': '', 'size': 0, 'version': ''}
            size = int(stored.get('size') or 0)
            encoded = stored.get('data')
            if not size and encoded:
                # Legacy docs saved before the size field existed.
                try:
                    size = len(base64.b64decode(str(encoded), validate=True))
                except (ValueError, TypeError):
                    size = 0
            if not size and not encoded and stored.get('filename'):
                # Legacy doc read LIGHT (no data): one-time backfill of
                # the byte size so polls stay light forever after.
                try:
                    full = await self.db.get_setting(OVERLAY_SETTING_KEY)
                    if isinstance(full, dict) and full.get('data'):
                        size = len(base64.b64decode(
                            str(full['data']), validate=True))
                        if size:
                            await self.db.set_setting(
                                OVERLAY_SETTING_KEY, {**full, 'size': size})
                except Exception:
                    pass
            if size or stored.get('filename'):
                return {
                    'mode': 'custom',
                    'enabled': True,
                    'filename': str(stored.get('filename') or 'overlay'),
                    'content_type': str(stored.get('content_type') or 'image/png'),
                    'size': size,
                    'version': str(stored.get('updated') or size),
                }
        return default_overlay_state()

    async def overlay_public(self) -> dict[str, Any]:
        return _overlay_public(await self.overlay_state())

    async def overlay_record(self) -> dict[str, Any] | None:
        '''Overlay bytes + metadata for image serving and rendering (None = no overlay).

        Cached for 60s (invalidated on save/remove/reset): a batch of
        receipts shares one decoded copy instead of re-decoding the
        multi-MB base64 blob per image.'''
        if self._overlay_cache is not None \
                and time.monotonic() - self._overlay_cached_at < 60:
            return self._overlay_cache
        result = await self._load_overlay_record()
        self._overlay_cache = result
        self._overlay_cached_at = time.monotonic()
        return result

    async def _load_overlay_record(self) -> dict[str, Any] | None:
        stored = await self.db.get_setting(OVERLAY_SETTING_KEY)
        if isinstance(stored, dict):
            if stored.get('removed'):
                return None
            encoded = stored.get('data')
            if encoded:
                try:
                    raw = base64.b64decode(str(encoded), validate=True)
                except (ValueError, TypeError):
                    raw = b''
                if raw:
                    state = await self.overlay_state()
                    return {**state, 'raw': raw}
        if RECEIPT_OVERLAY_IMAGE.is_file():
            state = default_overlay_state()
            return {**state, 'raw': RECEIPT_OVERLAY_IMAGE.read_bytes()}
        return None

    async def save_overlay(self, data, filename: str | None = None) -> dict[str, Any]:
        raw, content_type, name = decode_overlay_upload(data, filename)
        await self.db.set_setting(OVERLAY_SETTING_KEY, {
            'filename': name,
            'content_type': content_type,
            'data': base64.b64encode(raw).decode('ascii'),
            'size': len(raw),
            'updated': str(int(time.time() * 1000)),
        })
        self._invalidate_overlay_cache()
        return await self.overlay_public()

    async def remove_overlay(self) -> dict[str, Any]:
        await self.db.set_setting(OVERLAY_SETTING_KEY, {
            'removed': True,
            'updated': str(int(time.time() * 1000)),
        })
        self._invalidate_overlay_cache()
        return await self.overlay_public()

    async def reset_overlay(self) -> dict[str, Any]:
        await self.db.delete_setting(OVERLAY_SETTING_KEY)
        self._invalidate_overlay_cache()
        return await self.overlay_public()

    def templates(self) -> list[dict[str, Any]]:
        return list_templates()

    async def generate(self, template_id: str | None = None,
                       config: dict[str, Any] | None = None) -> dict[str, Any]:
        cfg = config or await self.get_config()
        meta = resolve_template(template_id)
        template_path = (TEMPLATES_DIR / meta['path']).resolve()
        modifier = _pick_modifier(template_path)
        generator = IndianDataGenerator(int(cfg.get('data_realism_level', 3)))
        data = generator.generate_complete_transaction(cfg, app=modifier.data_style)
        rendered_html = modifier.modify(data)
        overlay = await self.overlay_record()
        jpeg = await self._snapshot().capture(rendered_html, template_path,
                                              overlay=overlay)
        amount = int(data['amount'])
        transaction = {
            'receiver_name': data['receiver_name'],
            'receiver_upi': data['receiver_upi'],
            'payer_name': data['payer_name'],
            'receiver_bank': data['receiver_bank'],
            'payer_bank': data['payer_bank'],
            'amount': amount,
            'amount_text': f'₹{amount:,}',
            'utr': data['utr'],
            'rrn': data['rrn'],
            'datetime': data['datetime'].isoformat(),
            'datetime_formatted': data['datetime_formatted'],
        }
        return {
            'jpeg': jpeg,
            'image': 'data:image/jpeg;base64,' + base64.b64encode(jpeg).decode('ascii'),
            'caption': _snapshot_caption(template_path, data),
            'transaction': transaction,
            'template': meta,
        }

    async def generate_batch(self, template_id: str | None = None,
                             config: dict[str, Any] | None = None,
                             limit: int | None = None,
                             on_error=None) -> list[dict[str, Any]]:
        '''Generate receipts for a batch run.

        An explicit template id generates `limit` fresh receipts OF THAT
        TEMPLATE (limit from the argument or cfg batch_limit; 0/missing
        means 1). Blank, 'all' or 'random' generates `limit` images
        across templates (0 = every template once; positive repeats
        shuffled templates when the count exceeds the template count).
        `on_error(meta, exc)` is called for templates that fail to render.'''
        cfg = config or await self.get_config()
        if limit is None:
            try:
                limit = int(cfg.get('batch_limit') or 0)
            except (TypeError, ValueError):
                limit = 0
        wanted = str(template_id or '').strip()
        # Bound the WHOLE generate() pipeline (HTML render + overlay
        # decode + capture), not just the capture step: an unbounded
        # gather let every image's pre-capture work pile up in memory
        # and OOM-killed the process on 512 MB instances mid-batch.
        gate = asyncio.Semaphore(default_capture_concurrency())

        async def _gen_bounded(template_id):
            async with gate:
                try:
                    return await self.generate(template_id, config=cfg)
                except Exception:
                    # One retry on a fresh capture/browser (a wedged
                    # renderer fails every later image otherwise).
                    logger.warning(
                        'Payment screenshot retry for %s after failure',
                        template_id, exc_info=True)
                    return await self.generate(template_id, config=cfg)

        if wanted and wanted.casefold() not in ('all', 'random'):
            meta = resolve_template(wanted)
            count = limit if limit and limit > 0 else 1
            outcomes = await asyncio.gather(
                *(_gen_bounded(meta['id']) for _ in range(count)),
                return_exceptions=True)
            results = []
            first_error = None
            for outcome in outcomes:
                if isinstance(outcome, Exception):
                    if first_error is None:
                        first_error = outcome
                    if on_error is not None:
                        on_error(meta, outcome)
                    else:
                        logger.warning(
                            'Could not generate payment screenshot %s (%s)',
                            meta.get('id'), type(outcome).__name__)
                else:
                    results.append(outcome)
            if not results and first_error is not None \
                    and on_error is None:
                raise first_error
            return results
        order = batch_template_order(self.templates(), limit)
        outcomes = await asyncio.gather(
            *(_gen_bounded(meta['id']) for meta in order),
            return_exceptions=True)
        results = []
        for meta, outcome in zip(order, outcomes):
            if isinstance(outcome, Exception):
                logger.warning('Could not generate payment screenshot %s (%s)',
                               meta.get('id'), type(outcome).__name__)
                if on_error is not None:
                    on_error(meta, outcome)
            else:
                results.append(outcome)
        return results

    async def close(self) -> None:
        if self._engine is not None:
            await self._engine.close()
            self._engine = None
