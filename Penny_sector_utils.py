
# Penny_sector_utils.py



def get_sector_from_name(name):
    # Fallback keyword-based mapping
    name = name.lower()
    if 'infra' in name or 'construction' in name:
        return 'Infrastructure'
    elif 'electric' in name or 'ev' in name:
        return 'EV'
    elif 'capital' in name or 'machinery' in name:
        return 'Capital Goods'
    elif 'rail' in name:
        return 'Railways'
    elif 'energy' in name or 'green' in name:
        return 'Green Energy'
    else:
        return 'Other'

def get_sector_robust(sector_yf, name):
    # Prefer yfinance sector code if present, else fallback
    if sector_yf and sector_yf in ['Infrastructure', 'Capital Goods', 'EV', 'Railways', 'Green Energy']:
        return sector_yf
    return get_sector_from_name(name)

