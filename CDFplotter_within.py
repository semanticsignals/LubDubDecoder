import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from scipy.signal import argrelextrema
from scipy import stats

# Subjects to exclude from CDF calculations (subject_name: [signal_types])
EXCLUDE_FROM_CDF = {
    # 'iman': ['scg', 'gcg'],
    # 'lance': ['gcg'],
    # 'regina': ['scg'],
    # 'seungjoo': ['scg']
    'scg_iman_spk_earphones',
    'gcg_iman_spk_earphones',
    'gcg_lance_spk_earphones',
    'scg_regina_spk_earphones',
    'scg_seungjoo_spk_earphones',
    'gcg_eric_spk_earphones'
}

# Output folder for CDF plots
save_folder = "graphs/CDF/within"
detail_save_folder = "graphs/CDF/fiducial"
os.makedirs(save_folder, exist_ok=True)
os.makedirs(detail_save_folder, exist_ok=True)

signal_types = ['scg']
devices = ['spk_earphones']

def manual_scg_spk(user_folder, signal_type, device, gt_seg, pred_seg, gt_AO, pred_AO, gt_MC, pred_MC, gt_IM, pred_IM, gt_MA, pred_MA, gt_RE, pred_RE):
    # Only for scg, spk_earphones
    if signal_type != 'scg' or device != 'spk_earphones':
        return gt_AO, pred_AO, gt_MC, pred_MC, gt_IM, pred_IM, gt_MA, pred_MA, gt_RE, pred_RE
    # art: IM是AO前第二个局部最小值，MC为0~IM之间倒数第一个局部最大值
    if 'art' in user_folder:
        # IM: AO左侧（0~AO）找所有局部最小值，取倒数第二个
        gt_IM_search = gt_seg[:gt_AO]
        gt_IM_minima = argrelextrema(gt_IM_search, np.less)[0]
        if len(gt_IM_minima) >= 2:
            gt_IM = gt_IM_minima[-2]
        elif len(gt_IM_minima) == 1:
            gt_IM = gt_IM_minima[0]
        else:
            gt_IM = np.argmin(gt_IM_search)
        pred_IM_search = pred_seg[:pred_AO]
        pred_IM_minima = argrelextrema(pred_IM_search, np.less)[0]
        if len(pred_IM_minima) >= 2:
            pred_IM = pred_IM_minima[-2]
        elif len(pred_IM_minima) == 1:
            pred_IM = pred_IM_minima[0]
        else:
            pred_IM = np.argmin(pred_IM_search)
        # MC: IM左侧（0~IM）找所有局部最大值，取最后一个
        gt_MC_search2 = gt_seg[:gt_IM]
        gt_MC_maxima = argrelextrema(gt_MC_search2, np.greater)[0]
        gt_MC = gt_MC_maxima[-1] if len(gt_MC_maxima) > 0 else np.argmax(gt_MC_search2)
        pred_MC_search2 = pred_seg[:pred_IM]
        pred_MC_maxima = argrelextrema(pred_MC_search2, np.greater)[0]
        pred_MC = pred_MC_maxima[-1] if len(pred_MC_maxima) > 0 else np.argmax(pred_MC_search2)
    # daniel：RE为150-200间的最大值
    elif 'daniel' in user_folder:
        gt_RE = np.argmax(gt_seg[150:200]) + 150
        pred_RE = np.argmax(pred_seg[150:200]) + 150
        return gt_AO, pred_AO, gt_MC, pred_MC, gt_IM, pred_IM, gt_MA, pred_MA, gt_RE, pred_RE
    # shivam: MC在70-80找peak
    elif 'shivam' in user_folder:
        gt_MC_search = gt_seg[50:80]
        gt_MC_maxima = argrelextrema(gt_MC_search, np.greater)[0]
        gt_MC = gt_MC_maxima[-1] + 50 if len(gt_MC_maxima) > 0 else np.argmax(gt_MC_search) + 50
        pred_MC_search = pred_seg[50:80]
        pred_MC_maxima = argrelextrema(pred_MC_search, np.greater)[0]
        pred_MC = pred_MC_maxima[-1] + 50 if len(pred_MC_maxima) > 0 else np.argmax(pred_MC_search) + 50
    # yibo和yiwen：RE是MA之后第一个局部max值
    elif 'yibo' in user_folder :
        gt_RE_search = gt_seg[gt_MA:]
        gt_RE_maxima = argrelextrema(gt_RE_search, np.greater)[0]
        gt_RE = gt_RE_maxima[0] + gt_MA if len(gt_RE_maxima) > 0 else np.argmax(gt_RE_search) + gt_MA
        pred_RE_search = pred_seg[pred_MA:]
        pred_RE_maxima = argrelextrema(pred_RE_search, np.greater)[0]
        pred_RE = pred_RE_maxima[0] + pred_MA if len(pred_RE_maxima) > 0 else np.argmax(pred_RE_search) + pred_MA
        if gt_MC < 70: # 
            gt_MC_search = gt_seg[70:90]
            gt_MC = np.argmax(gt_MC_search) + 70
        if pred_MC < 70:
            pred_MC_search = pred_seg[70:90]
            pred_MC = np.argmax(pred_MC_search) + 70
        return gt_AO, pred_AO, gt_MC, pred_MC, gt_IM, pred_IM, gt_MA, pred_MA, gt_RE, pred_RE
    elif 'yiwen' in user_folder:
        gt_RE_search = gt_seg[gt_MA:]
        gt_RE_maxima = argrelextrema(gt_RE_search, np.greater)[0]
        gt_RE = gt_RE_maxima[0] + gt_MA if len(gt_RE_maxima) > 0 else np.argmax(gt_RE_search) + gt_MA
        pred_RE_search = pred_seg[pred_MA:]
        pred_RE_maxima = argrelextrema(pred_RE_search, np.greater)[0]
        pred_RE = pred_RE_maxima[0] + pred_MA if len(pred_RE_maxima) > 0 else np.argmax(pred_RE_search) + pred_MA
        return gt_AO, pred_AO, gt_MC, pred_MC, gt_IM, pred_IM, gt_MA, pred_MA, gt_RE, pred_RE
    # yuxing：AO在95-105找max，IM是AO前第二个局部最小值，MC事IM前第一个局部最大值
    elif 'yuxing' in user_folder:
        gt_AO_search = gt_seg[95:105]
        gt_AO_maxima = argrelextrema(gt_AO_search, np.greater)[0]
        gt_AO = gt_AO_maxima[np.argmax(gt_AO_search[gt_AO_maxima])] + 95 if len(gt_AO_maxima) > 0 else np.argmax(gt_AO_search) + 95
        pred_AO_search = pred_seg[95:105]
        pred_AO_maxima = argrelextrema(pred_AO_search, np.greater)[0]
        pred_AO = pred_AO_maxima[np.argmax(pred_AO_search[pred_AO_maxima])] + 95 if len(pred_AO_maxima) > 0 else np.argmax(pred_AO_search) + 95
        # IM: AO左侧（0~AO）找所有局部最小值，取倒数第二个
        gt_IM_search = gt_seg[:gt_AO]
        gt_IM_minima = argrelextrema(gt_IM_search, np.less)[0]
        if len(gt_IM_minima) >= 2:
            gt_IM = gt_IM_minima[-2]
        elif len(gt_IM_minima) == 1:
            gt_IM = gt_IM_minima[0]
        else:
            gt_IM = np.argmin(gt_IM_search)
        pred_IM_search = pred_seg[:pred_AO]
        pred_IM_minima = argrelextrema(pred_IM_search, np.less)[0]
        if len(pred_IM_minima) >= 2:
            pred_IM = pred_IM_minima[-2]
        elif len(pred_IM_minima) == 1:
            pred_IM = pred_IM_minima[0]
        else:
            pred_IM = np.argmin(pred_IM_search)
        # MC: IM左侧（0~IM）找所有局部最大值，取最后一个
        gt_MC_search2 = gt_seg[:gt_IM]
        gt_MC_maxima = argrelextrema(gt_MC_search2, np.greater)[0]
        gt_MC = gt_MC_maxima[-1] if len(gt_MC_maxima) > 0 else np.argmax(gt_MC_search2)
        pred_MC_search2 = pred_seg[:pred_IM]
        pred_MC_maxima = argrelextrema(pred_MC_search2, np.greater)[0]
        pred_MC = pred_MC_maxima[-1] if len(pred_MC_maxima) > 0 else np.argmax(pred_MC_search2)
    # zhaofeng：MA在AO-130之间找最小值，RE随后用正常的方法
    elif 'zhaofeng' in user_folder:
        gt_MA_search = gt_seg[gt_AO:130]
        gt_MA = np.argmin(gt_MA_search) + gt_AO
        search_end_RE = 170
        pred_RE_search = pred_seg[pred_MA:search_end_RE]
        pred_RE_maxima = argrelextrema(pred_RE_search, np.greater, order=6)[0]
        pred_RE = pred_RE_maxima[0] + pred_MA if len(pred_RE_maxima) > 0 else np.argmax(pred_RE_search) + pred_MA
        pred_MA_search = pred_seg[pred_AO:130]
        pred_MA = np.argmin(pred_MA_search) + pred_AO
        gt_RE_search = gt_seg[gt_MA:search_end_RE]
        gt_RE_maxima = argrelextrema(gt_RE_search, np.greater, order=6)[0]
        gt_RE = gt_RE_maxima[0] + gt_MA if len(gt_RE_maxima) > 0 else np.argmax(gt_RE_search) + gt_MA

        gt_MC_search = gt_seg[70:gt_AO]
        gt_MC_maxima = argrelextrema(gt_MC_search, np.greater)[0]
        gt_MC = gt_MC_maxima[-1] + 70 if len(gt_MC_maxima) > 0 else np.argmax(gt_MC_search) + 70
        pred_MC_search = pred_seg[70:pred_AO]
        pred_MC_maxima = argrelextrema(pred_MC_search, np.greater)[0]
        pred_MC = pred_MC_maxima[-1] + 70 if len(pred_MC_maxima) > 0 else np.argmax(pred_MC_search) + 70
    elif 'eric' in user_folder:
        # IM是AO前第一个局部最小值，MC为IM前第一个局部最大值
        gt_IM_search = gt_seg[:gt_AO]
        gt_IM_minima = argrelextrema(gt_IM_search, np.less, order=6)[0]
        if len(gt_IM_minima) >= 1:
            gt_IM = gt_IM_minima[-1]
        else:
            gt_IM = np.argmin(gt_IM_search)
        pred_IM_search = pred_seg[:pred_AO]
        pred_IM_minima = argrelextrema(pred_IM_search, np.less, order=6)[0]
        if len(pred_IM_minima) >= 1:
            pred_IM = pred_IM_minima[-1]
        else:
            pred_IM = np.argmin(pred_IM_search)
        gt_MC_search = gt_seg[:gt_IM]
        gt_MC_maxima = argrelextrema(gt_MC_search, np.greater, order=6)[0]
        gt_MC = gt_MC_maxima[-1] if len(gt_MC_maxima) > 0 else np.argmax(gt_MC_search)
        pred_MC_search = pred_seg[:pred_IM]
        pred_MC_maxima = argrelextrema(pred_MC_search, np.greater, order=6)[0]
        pred_MC = pred_MC_maxima[-1] if len(pred_MC_maxima) > 0 else np.argmax(pred_MC_search)
    elif 'lance' in user_folder:
        # IM是AO前第一个局部最小值，MC为IM前第一个局部最大值
        gt_IM_search = gt_seg[:gt_AO]
        gt_IM_minima = argrelextrema(gt_IM_search, np.less, order=3)[0]
        if len(gt_IM_minima) >= 1:
            gt_IM = gt_IM_minima[-1]
        else:
            gt_IM = np.argmin(gt_IM_search)
        pred_IM_search = pred_seg[:pred_AO]
        pred_IM_minima = argrelextrema(pred_IM_search, np.less, order=3)[0]
        if len(pred_IM_minima) >= 1:
            pred_IM = pred_IM_minima[-1]
        else:
            pred_IM = np.argmin(pred_IM_search)
        gt_MC_search = gt_seg[:gt_IM]
        gt_MC_maxima = argrelextrema(gt_MC_search, np.greater, order=3)[0]
        gt_MC = gt_MC_maxima[-1] if len(gt_MC_maxima) > 0 else np.argmax(gt_MC_search)
        pred_MC_search = pred_seg[:pred_IM]
        pred_MC_maxima = argrelextrema(pred_MC_search, np.greater, order=3)[0]
        pred_MC = pred_MC_maxima[-1] if len(pred_MC_maxima) > 0 else np.argmax(pred_MC_search)
        # MA是AO后第一个局部最小值，RE为MA后第一个局部最大值
        gt_MA_search = gt_seg[gt_AO:]
        gt_MA_minima = argrelextrema(gt_MA_search, np.less, order=3)[0]
        gt_MA = gt_MA_minima[0] + gt_AO if len(gt_MA_minima) > 0 else np.argmin(gt_MA_search) + gt_AO
        pred_MA_search = pred_seg[pred_AO:]
        pred_MA_minima = argrelextrema(pred_MA_search, np.less, order=3)[0]
        pred_MA = pred_MA_minima[0] + pred_AO if len(pred_MA_minima) > 0 else np.argmin(pred_MA_search) + pred_AO
        gt_RE_search = gt_seg[gt_MA:]
        gt_RE_maxima = argrelextrema(gt_RE_search, np.greater, order=3)[0]
        gt_RE = gt_RE_maxima[0] + gt_MA if len(gt_RE_maxima) > 0 else np.argmax(gt_RE_search) + gt_MA
        pred_RE_search = pred_seg[pred_MA:]
        pred_RE_maxima = argrelextrema(pred_RE_search, np.greater, order=3)[0]
        pred_RE = pred_RE_maxima[0] + pred_MA if len(pred_RE_maxima) > 0 else np.argmax(pred_RE_search) + pred_MA

    return gt_AO, pred_AO, gt_MC, pred_MC, gt_IM, pred_IM, gt_MA, pred_MA, gt_RE, pred_RE

def manual_gcg_spk(user_folder, signal_type, device, gt_seg, pred_seg, gt_AO, pred_AO, gt_MC, pred_MC, gt_IM, pred_IM, gt_MA, pred_MA, gt_RE, pred_RE):
    # 仅针对gcg, spk_earphones
    if signal_type != 'gcg' or device != 'spk_earphones':
        return gt_AO, pred_AO, gt_MC, pred_MC, gt_IM, pred_IM, gt_MA, pred_MA, gt_RE, pred_RE
    # art, bert: MA为AO后第一个local min, RE为MA后第一个local max
    if 'art' in user_folder or 'bert' in user_folder:
        gt_MA_search = gt_seg[gt_AO:]
        gt_MA_minima = argrelextrema(gt_MA_search, np.less)[0]
        gt_MA = gt_MA_minima[0] + gt_AO if len(gt_MA_minima) > 0 else np.argmin(gt_MA_search) + gt_AO
        pred_MA_search = pred_seg[pred_AO:]
        pred_MA_minima = argrelextrema(pred_MA_search, np.less)[0]
        pred_MA = pred_MA_minima[0] + pred_AO if len(pred_MA_minima) > 0 else np.argmin(pred_MA_search) + pred_AO
        gt_RE_search = gt_seg[120:150]
        gt_RE = np.argmax(gt_RE_search) + 120
        pred_RE_search = pred_seg[120:150]
        pred_RE = np.argmax(pred_RE_search) + 120
    # daniel: RE为150-200间的最大值
    elif 'daniel' in user_folder:
        gt_RE = np.argmax(gt_seg[150:200]) + 150
        pred_RE = np.argmax(pred_seg[150:200]) + 150
        return gt_AO, pred_AO, gt_MC, pred_MC, gt_IM, pred_IM, gt_MA, pred_MA, gt_RE, pred_RE
    # david: IM为AO前的第1个local min，MC为IM前的peak
    elif 'david' in user_folder:
        gt_IM_search = gt_seg[:gt_AO]
        gt_IM_minima = argrelextrema(gt_IM_search, np.less)[0]
        if len(gt_IM_minima) >= 1:
            gt_IM = gt_IM_minima[-1]
        else:
            gt_IM = np.argmin(gt_IM_search)
        pred_IM_search = pred_seg[:pred_AO]
        pred_IM_minima = argrelextrema(pred_IM_search, np.less)[0]
        if len(pred_IM_minima) >= 1:
            pred_IM = pred_IM_minima[-1]
        else:
            pred_IM = np.argmin(pred_IM_search)
        gt_MC_search2 = gt_seg[:gt_IM]
        gt_MC_peaks = find_peaks(gt_MC_search2)[0]
        gt_MC = gt_MC_peaks[-1] if len(gt_MC_peaks) > 0 else np.argmax(gt_MC_search2)
        pred_MC_search2 = pred_seg[:pred_IM]
        pred_MC_peaks = find_peaks(pred_MC_search2)[0]
        pred_MC = pred_MC_peaks[-1] if len(pred_MC_peaks) > 0 else np.argmax(pred_MC_search2)
    # duc: IM为95之前的第二个local min，MC为IM之前的最大值max
    elif 'duc' in user_folder:
        gt_IM_search = gt_seg[:95]
        gt_IM_minima = argrelextrema(gt_IM_search, np.less)[0]
        if len(gt_IM_minima) >= 2:
            gt_IM = gt_IM_minima[-2]
        elif len(gt_IM_minima) == 1:
            gt_IM = gt_IM_minima[0]
        else:
            gt_IM = np.argmin(gt_IM_search)
        pred_IM_search = pred_seg[:95]
        pred_IM_minima = argrelextrema(pred_IM_search, np.less)[0]
        if len(pred_IM_minima) >= 2:
            pred_IM = pred_IM_minima[-2]
        elif len(pred_IM_minima) == 1:
            pred_IM = pred_IM_minima[0]
        else:
            pred_IM = np.argmin(pred_IM_search)
        gt_MC_search2 = gt_seg[:gt_IM]
        gt_MC = np.argmax(gt_MC_search2)
        pred_MC_search2 = pred_seg[:pred_IM]
        pred_MC = np.argmax(pred_MC_search2)
    # jiangyifei: RE为100-140之间的最后一个peak
    elif 'jiangyifei' in user_folder:
        gt_RE_search = gt_seg[100:140]
        gt_RE_peaks = argrelextrema(gt_RE_search, np.greater)[0]
        gt_RE = gt_RE_peaks[-1] + 100 if len(gt_RE_peaks) > 0 else np.argmax(gt_RE_search) + 100
        pred_RE_search = pred_seg[100:140]
        pred_RE_peaks = argrelextrema(pred_RE_search, np.greater)[0]
        pred_RE = pred_RE_peaks[-1] + 100 if len(pred_RE_peaks) > 0 else np.argmax(pred_RE_search) + 100
        return gt_AO, pred_AO, gt_MC, pred_MC, gt_IM, pred_IM, gt_MA, pred_MA, gt_RE, pred_RE
    # lydia: MC在40-70之间找peak，无则max；IM是50-100之间的min
    elif 'lydia' in user_folder:
        gt_MC_search = gt_seg[40:70]
        gt_MC_maxima = argrelextrema(gt_MC_search, np.greater)[0]
        gt_MC = gt_MC_maxima[-1] + 40 if len(gt_MC_maxima) > 0 else np.argmax(gt_MC_search) + 40
        pred_MC_search = pred_seg[40:70]
        pred_MC_maxima = argrelextrema(pred_MC_search, np.greater)[0]
        pred_MC = pred_MC_maxima[-1] + 40 if len(pred_MC_maxima) > 0 else np.argmax(pred_MC_search) + 40
        gt_IM_search = gt_seg[50:100]
        gt_IM = np.argmin(gt_IM_search) + 50
        pred_IM_search = pred_seg[50:100]
        pred_IM = np.argmin(pred_IM_search) + 50
    # qiushi: MA是100-130之间的min，RE为MA后第一个local max
    elif 'qiushi' in user_folder:
        gt_MA_search = gt_seg[100:130]
        gt_MA = np.argmin(gt_MA_search) + 100
        pred_MA_search = pred_seg[100:130]
        pred_MA = np.argmin(pred_MA_search) + 100
        gt_RE_search = gt_seg[gt_MA:]
        gt_RE_maxima = argrelextrema(gt_RE_search, np.greater)[0]
        gt_RE = gt_RE_maxima[0] + gt_MA if len(gt_RE_maxima) > 0 else np.argmax(gt_RE_search) + gt_MA
        pred_RE_search = pred_seg[pred_MA:]
        pred_RE_maxima = argrelextrema(pred_RE_search, np.greater)[0]
        pred_RE = pred_RE_maxima[0] + pred_MA if len(pred_RE_maxima) > 0 else np.argmax(pred_RE_search) + pred_MA
    # shivam: MA是120-150之间的min
    elif 'shivam' in user_folder:
        gt_MA_search = gt_seg[120:150]
        gt_MA = np.argmin(gt_MA_search) + 120
        pred_MA_search = pred_seg[120:150]
        pred_MA = np.argmin(pred_MA_search) + 120
    # yibo: MC是70-100之间的max，随后正常找IM
    elif 'yibo' in user_folder:
        gt_MC_search = gt_seg[70:100]
        gt_MC_maxima = argrelextrema(gt_MC_search, np.greater)[0]
        gt_MC = gt_MC_maxima[-1] + 70 if len(gt_MC_maxima) > 0 else np.argmax(gt_MC_search) + 70
        pred_MC_search = pred_seg[70:100]
        pred_MC_maxima = argrelextrema(pred_MC_search, np.greater)[0]
        pred_MC = pred_MC_maxima[-1] + 70 if len(pred_MC_maxima) > 0 else np.argmax(pred_MC_search) + 70
        # IM: MC~AO之间的min
        gt_IM_search = gt_seg[gt_MC:gt_AO] if gt_AO > gt_MC else gt_seg[gt_MC:gt_MC+1]
        pred_IM_search = pred_seg[pred_MC:pred_AO] if pred_AO > pred_MC else pred_seg[pred_MC:pred_MC+1]
        gt_IM = np.argmin(gt_IM_search) + gt_MC
        pred_IM = np.argmin(pred_IM_search) + pred_MC
    # yuxing: 先找IM，IM为50-100之间的min，随后MC为其前第一个local max
    elif 'yuxing' in user_folder:
        gt_IM_search = gt_seg[50:100]
        gt_IM = np.argmin(gt_IM_search) + 50
        pred_IM_search = pred_seg[50:100]
        pred_IM = np.argmin(pred_IM_search) + 50
        gt_MC_search2 = gt_seg[:gt_IM]
        gt_MC_maxima = argrelextrema(gt_MC_search2, np.greater)[0]
        gt_MC = gt_MC_maxima[-1] if len(gt_MC_maxima) > 0 else np.argmax(gt_MC_search2)
        pred_MC_search2 = pred_seg[:pred_IM]
        pred_MC_maxima = argrelextrema(pred_MC_search2, np.greater)[0]
        pred_MC = pred_MC_maxima[-1] if len(pred_MC_maxima) > 0 else np.argmax(pred_MC_search2)
    elif 'siqi' in user_folder:
        gt_MA_search = gt_seg[gt_AO:150]
        gt_MA = argrelextrema(gt_MA_search, np.less, order=6)[0]
        gt_MA = gt_MA[0] + gt_AO if len(gt_MA) > 0 else np.argmin(gt_MA_search) + gt_AO
        pred_MA_search = pred_seg[pred_AO:150]
        pred_MA = argrelextrema(pred_MA_search, np.less, order=6)[0]
        pred_MA = pred_MA[0] + pred_AO if len(pred_MA) > 0 else np.argmin(pred_MA_search) + pred_AO
        gt_RE_search = gt_seg[gt_MA:150]
        gt_RE_maxima = argrelextrema(gt_RE_search, np.greater, order=6)[0]
        gt_RE = gt_RE_maxima[0] + gt_MA if len(gt_RE_maxima) > 0 else np.argmax(gt_RE_search) + gt_MA
        pred_RE_search = pred_seg[pred_MA:150]
        pred_RE_maxima = argrelextrema(pred_RE_search, np.greater, order=6)[0]
        pred_RE = pred_RE_maxima[0] + pred_MA if len(pred_RE_maxima) > 0 else np.argmax(pred_RE_search) + pred_MA
    elif 'seungjoo' in user_folder:
        gt_IM = np.argmin(gt_seg[0:100])
        pred_IM = np.argmin(pred_seg[0:100])
        gt_MC_search = gt_seg[0:gt_IM]
        gt_MC_maxima = argrelextrema(gt_MC_search, np.greater)[0]
        gt_MC = gt_MC_maxima[-1] if len(gt_MC_maxima) > 0 else np.argmax(gt_MC_search)
        pred_MC_search = pred_seg[0:pred_IM]
        pred_MC_maxima = argrelextrema(pred_MC_search, np.greater)[0]
        pred_MC = pred_MC_maxima[-1] if len(pred_MC_maxima) > 0 else np.argmax(pred_MC_search)
    return gt_AO, pred_AO, gt_MC, pred_MC, gt_IM, pred_IM, gt_MA, pred_MA, gt_RE, pred_RE


for signal_type in signal_types:
    for device in devices:
        eval_parent = f"eval/within/{signal_type}/{device}"
        user_folders = [d for d in os.listdir(eval_parent) if os.path.isdir(os.path.join(eval_parent, d))]
        user_folders = sorted(user_folders)

        # Collect timing errors for all users
        timing_errors_AO = []
        timing_errors_MC = []
        timing_errors_IM = []
        timing_errors_MA = []
        timing_errors_RE = []
        
        # Track errors by session for statistical testing
        timing_errors_by_session = {
            'AO': {}, 'MC': {}, 'IM': {}, 'MA': {}, 'RE': {}
        }

        def RE_search(signal, start_idx, end_idx):
            search = signal[start_idx:end_idx]
            if len(search) > 2:
                peaks, _ = find_peaks(search)
                peaks = [p for p in peaks if p != 0 and p != len(search)-1]
                if peaks:
                    local = peaks[np.argmax(search[peaks])]
                    return local + start_idx
                else:
                    candidates = np.argsort(search)[::-1]
                    for idx in candidates:
                        if idx != 0 and idx != len(search)-1:
                            return idx + start_idx
                    return np.argmax(search) + start_idx
            else:
                return np.argmax(search) + start_idx

        for user_folder in user_folders:
            eval_dir = os.path.join(eval_parent, user_folder)
            files = os.listdir(eval_dir)
            gt_files = sorted([f for f in files if f.startswith('groundtruth_') and f.endswith('.npy')])
            pred_files = sorted([f for f in files if f.startswith('prediction_') and f.endswith('.npy')])
            
            # Track errors for this user
            user_errors = {
                'AO': [], 'MC': [], 'IM': [], 'MA': [], 'RE': []
            }
            
            # Create a folder to save per-segment plots for this user
            user_save_folder = os.path.join(detail_save_folder, 'within', f'{signal_type}', f'{device}', f'{user_folder}')
            os.makedirs(user_save_folder, exist_ok=True)
            for gt_file, pred_file in zip(gt_files, pred_files):
                # Extract session identifier from filename
                session_id = gt_file.split('_')[-1].split('.')[0]  # Extract session identifier
                
                gt = np.load(os.path.join(eval_dir, gt_file))
                pred = np.load(os.path.join(eval_dir, pred_file))
                plt.figure(figsize=(16, 8))
                for i in range(gt.shape[0]):
                    ax = plt.subplot(4, 4, i+1)
                    gt_seg = gt[i]
                    pred_seg = pred[i]
                    # AO peak: 80~120
                    search_start_AO, search_end_AO = 80, 120
                    gt_AO_search = gt_seg[search_start_AO:search_end_AO]
                    pred_AO_search = pred_seg[search_start_AO:search_end_AO]
                    gt_AO_peaks, gt_AO_props = find_peaks(gt_AO_search, prominence=1)
                    pred_AO_peaks, pred_AO_props = find_peaks(pred_AO_search, prominence=1)
                    gt_AO = gt_AO_peaks[np.argmax(gt_AO_props['prominences'])] + search_start_AO if len(gt_AO_peaks) > 0 else np.argmax(gt_AO_search) + search_start_AO
                    pred_AO = pred_AO_peaks[np.argmax(pred_AO_props['prominences'])] + search_start_AO if len(pred_AO_peaks) > 0 else np.argmax(pred_AO_search) + search_start_AO

                    # MC peak: 30~80
                    search_start_MC, search_end_MC = 30, 80
                    gt_MC_search = gt_seg[search_start_MC:search_end_MC]
                    pred_MC_search = pred_seg[search_start_MC:search_end_MC]
                    gt_MC_peaks, gt_MC_props = find_peaks(gt_MC_search, prominence=1)
                    pred_MC_peaks, pred_MC_props = find_peaks(pred_MC_search, prominence=1)
                    gt_MC = gt_MC_peaks[0] + search_start_MC if len(gt_MC_peaks) > 0 else np.argmax(gt_MC_search) + search_start_MC
                    pred_MC = pred_MC_peaks[0] + search_start_MC if len(pred_MC_peaks) > 0 else np.argmax(pred_MC_search) + search_start_MC

                    # IM trough: min between MC and AO
                    gt_IM_search = gt_seg[gt_MC:gt_AO] if gt_AO > gt_MC else gt_seg[gt_MC:gt_MC+1]
                    pred_IM_search = pred_seg[pred_MC:pred_AO] if pred_AO > pred_MC else pred_seg[pred_MC:pred_MC+1]
                    gt_IM = np.argmin(gt_IM_search) + gt_MC
                    pred_IM = np.argmin(pred_IM_search) + pred_MC

                    # MA peak: min between AO and 150
                    search_end_MA = 150
                    gt_MA_search = gt_seg[gt_AO:search_end_MA]
                    pred_MA_search = pred_seg[pred_AO:search_end_MA]
                    gt_MA = np.argmin(gt_MA_search) + gt_AO
                    pred_MA = np.argmin(pred_MA_search) + pred_AO

                    # RE peak: max between MA and 170
                    search_end_RE = 170
                    gt_RE = RE_search(gt_seg, gt_MA, search_end_RE)
                    pred_RE = RE_search(pred_seg, pred_MA, search_end_RE)

                    gt_AO, pred_AO, gt_MC, pred_MC, gt_IM, pred_IM, gt_MA, pred_MA, gt_RE, pred_RE = manual_scg_spk(
                        user_folder, signal_type, device, gt_seg, pred_seg, gt_AO, pred_AO, gt_MC, pred_MC, gt_IM, pred_IM, gt_MA, pred_MA, gt_RE, pred_RE)
                    gt_AO, pred_AO, gt_MC, pred_MC, gt_IM, pred_IM, gt_MA, pred_MA, gt_RE, pred_RE = manual_gcg_spk(
                        user_folder, signal_type, device, gt_seg, pred_seg, gt_AO, pred_AO, gt_MC, pred_MC, gt_IM, pred_IM, gt_MA, pred_MA, gt_RE, pred_RE)
                    
                    # Check if this subject/signal_type should be excluded from CDF
                    subject_name = user_folder  # user_folder is the subject name
                    should_exclude = False
                    if subject_name in EXCLUDE_FROM_CDF:
                        should_exclude = True
                    
                    # Only add to CDF data if not excluded
                    if not should_exclude:
                        timing_errors_AO.append(abs(gt_AO - pred_AO))
                        timing_errors_MC.append(abs(gt_MC - pred_MC))
                        timing_errors_IM.append(abs(gt_IM - pred_IM))
                        timing_errors_MA.append(abs(gt_MA - pred_MA))
                        timing_errors_RE.append(abs(gt_RE - pred_RE))
                        
                        # Track by session
                        for fiducial, error in [('AO', abs(gt_AO - pred_AO)), ('MC', abs(gt_MC - pred_MC)), 
                                                ('IM', abs(gt_IM - pred_IM)), ('MA', abs(gt_MA - pred_MA)), 
                                                ('RE', abs(gt_RE - pred_RE))]:
                            if session_id not in timing_errors_by_session[fiducial]:
                                timing_errors_by_session[fiducial][session_id] = []
                            timing_errors_by_session[fiducial][session_id].append(error)
                            
                            # Track by user
                            user_errors[fiducial].append(error)

                    # Plot all segments in the batch with low alpha
                    ax.plot(gt_seg, color='blue', alpha=0.7)
                    ax.plot(pred_seg, color='orange', alpha=0.7)
                    # Mark AO, MC, IM for GT
                    ax.plot(gt_AO, gt_seg[gt_AO], 'ro', alpha=0.5)
                    ax.plot(gt_MC, gt_seg[gt_MC], 'mo', alpha=0.5)
                    ax.plot(gt_IM, gt_seg[gt_IM], 'co', alpha=0.5)
                    ax.plot(gt_MA, gt_seg[gt_MA], 'yo', alpha=0.5)
                    ax.plot(gt_RE, gt_seg[gt_RE], 'bo', alpha=0.5)
                    # Mark AO, MC, IM for Pred
                    ax.plot(pred_AO, pred_seg[pred_AO], 'r^', alpha=0.5)
                    ax.plot(pred_MC, pred_seg[pred_MC], 'm^', alpha=0.5)
                    ax.plot(pred_IM, pred_seg[pred_IM], 'c^', alpha=0.5)
                    ax.plot(pred_MA, pred_seg[pred_MA], 'y^', alpha=0.5)
                    ax.plot(pred_RE, pred_seg[pred_RE], 'b^', alpha=0.5)
                    ax.set_title(f"Sample {i}")
                    ax.grid(True)
                # Save the figure for this batch
                name = os.path.basename(gt_file).split(".")[0]
                plt.suptitle(f"User: {user_folder} - {name}")
                plt.tight_layout()
                plt.savefig(f'{user_save_folder}/{name}.png')
                plt.close()
            
            # Print statistics for this user
            print(f'\n{user_folder}:')
            
            # Convert to milliseconds and print per-user statistics
            for fiducial in ['MC', 'IM', 'AO', 'MA', 'RE']:
                if len(user_errors[fiducial]) > 0:
                    errors_ms = np.array(user_errors[fiducial]) / 500 * 1000
                    median_ms = np.median(errors_ms)
                    percentile_95_ms = np.percentile(errors_ms, 95)
                    print(f'  {fiducial}: median={median_ms:.1f} ms, 95th={percentile_95_ms:.1f} ms')
            
            print(f'  Detailed fiducial points saved to {user_save_folder}')

        
        # Helper function to compute bootstrap confidence interval
        def bootstrap_ci(data, statistic_func=np.median, n_bootstrap=10000, ci=95):
            """Compute bootstrap confidence interval for a given statistic."""
            bootstrapped_stats = []
            for _ in range(n_bootstrap):
                sample = np.random.choice(data, size=len(data), replace=True)
                bootstrapped_stats.append(statistic_func(sample))
            lower = np.percentile(bootstrapped_stats, (100 - ci) / 2)
            upper = np.percentile(bootstrapped_stats, 100 - (100 - ci) / 2)
            return lower, upper
        
        # Convert to milliseconds (assuming fs=500Hz)
        timing_errors_AO = np.array(timing_errors_AO) / 500 * 1000
        timing_errors_MC = np.array(timing_errors_MC) / 500 * 1000
        timing_errors_IM = np.array(timing_errors_IM) / 500 * 1000
        timing_errors_MA = np.array(timing_errors_MA) / 500 * 1000
        timing_errors_RE = np.array(timing_errors_RE) / 500 * 1000
        
        # Convert session errors to milliseconds
        for fiducial in ['AO', 'MC', 'IM', 'MA', 'RE']:
            for session_id in timing_errors_by_session[fiducial]:
                timing_errors_by_session[fiducial][session_id] = np.array(timing_errors_by_session[fiducial][session_id]) / 500 * 1000
        
        # Print statistical analysis
        print("\n" + "="*80)
        print(f"STATISTICAL ANALYSIS FOR {signal_type.upper()} - {device}")
        print("="*80)
        
        for fiducial, errors in [('AO', timing_errors_AO), ('MC', timing_errors_MC), 
                                 ('IM', timing_errors_IM), ('MA', timing_errors_MA), 
                                 ('RE', timing_errors_RE)]:
            median = np.median(errors)
            lower_ci_median, upper_ci_median = bootstrap_ci(errors, statistic_func=np.median)
            
            percentile_95 = np.percentile(errors, 95)
            lower_ci_95, upper_ci_95 = bootstrap_ci(errors, statistic_func=lambda x: np.percentile(x, 95))
            
            print(f"\n{fiducial}:")
            print(f"  Median timing error: {median:.1f} ms (95% CI [{lower_ci_median:.1f}, {upper_ci_median:.1f}])")
            print(f"  95th percentile timing error: {percentile_95:.1f} ms (95% CI [{lower_ci_95:.1f}, {upper_ci_95:.1f}])")
            
            # Perform Wilcoxon test across sessions if there are multiple sessions
            sessions = list(timing_errors_by_session[fiducial].keys())
            if len(sessions) >= 2:
                # For multiple sessions, compare first session with each other session
                session1_data = timing_errors_by_session[fiducial][sessions[0]]
                
                for i, session2 in enumerate(sessions[1:], 1):
                    session2_data = timing_errors_by_session[fiducial][session2]
                    
                    # Test for median differences
                    if len(session1_data) == len(session2_data):
                        # Wilcoxon signed-rank test (paired)
                        statistic_median, p_value_median = stats.wilcoxon(session1_data, session2_data)
                        test_name = "Wilcoxon signed-rank"
                    else:
                        # Mann-Whitney U test (unpaired)
                        statistic_median, p_value_median = stats.mannwhitneyu(session1_data, session2_data)
                        test_name = "Mann-Whitney U"
                    
                    print(f"  {test_name} test for median ({sessions[0]} vs {session2}): W = {statistic_median:.0f}, p = {p_value_median:.3f}")
                    
                    # Test for 95th percentile differences using the same method
                    # Use the same test as for median
                    if len(session1_data) == len(session2_data):
                        # Wilcoxon signed-rank test (paired)
                        statistic_95, p_value_95 = stats.wilcoxon(session1_data, session2_data)
                    else:
                        # Mann-Whitney U test (unpaired)
                        statistic_95, p_value_95 = stats.mannwhitneyu(session1_data, session2_data)
                    
                    # Calculate 95th percentiles for reporting
                    p95_session1 = np.percentile(session1_data, 95)
                    p95_session2 = np.percentile(session2_data, 95)
                    observed_diff = p95_session1 - p95_session2
                    
                    print(f"  {test_name} test for 95th percentile ({sessions[0]} vs {session2}): W = {statistic_95:.0f}, p = {p_value_95:.3f}, diff = {observed_diff:.1f} ms")
            else:
                print(f"  Only {len(sessions)} session(s) found, skipping cross-session comparison")
        
        print("="*80 + "\n")
        
        # Calculate percentage errors (heart beat cycle = 800ms)
        cycle_length_ms = 800
        percentage_errors_AO = (timing_errors_AO / cycle_length_ms) * 100
        percentage_errors_MC = (timing_errors_MC / cycle_length_ms) * 100
        percentage_errors_IM = (timing_errors_IM / cycle_length_ms) * 100
        percentage_errors_MA = (timing_errors_MA / cycle_length_ms) * 100
        percentage_errors_RE = (timing_errors_RE / cycle_length_ms) * 100

        # Plot CDFs
        fig, ax1 = plt.subplots(figsize=(7,5))
        
        # Create secondary x-axis for percentage errors
        ax2 = ax1.twiny()
        
        legend_labels = []
        for errors, perc_errors, label, label_percentage, color in zip(
            [timing_errors_MC, timing_errors_IM, timing_errors_AO, timing_errors_MA, timing_errors_RE],
            [percentage_errors_MC, percentage_errors_IM, percentage_errors_AO, percentage_errors_MA, percentage_errors_RE],
            ['MC', 'IM', 'AO', 'MA', 'RE'],
            ['MC (%)', 'IM (%)', 'AO (%)', 'MA (%)', 'RE (%)'],
            ['#297270', '#eb7852', '#16058b', '#9e169d', '#fcb431']
        ):
            # Plot timing error CDF (solid line) on primary x-axis
            sorted_errors = np.sort(errors)
            cdf = np.arange(1, len(sorted_errors)+1) / len(sorted_errors)
            ax1.plot(sorted_errors, cdf, linestyle='-', color=color, label=label, linewidth=2)
            
            # Plot percentage error CDF (dashed line) on secondary x-axis
            sorted_perc_errors = np.sort(perc_errors)
            cdf_perc = np.arange(1, len(sorted_perc_errors)+1) / len(sorted_perc_errors)
            ax2.plot(sorted_perc_errors, cdf_perc, linestyle='--', color=color, alpha=0.0, linewidth=2)
        
            # Mark 50% and 95% points for timing errors
            idx_50 = int(round(np.percentile(errors, 50)))
            idx_95 = int(round(np.percentile(errors, 95)))
            legend_labels.append(f'{label} (median={idx_50}ms, 95th={idx_95}ms)')
            print(f'{label} (median={idx_50}ms, 95th={idx_95}ms)')

            # Mark 50% and 95% points for percentage errors
            idx_50_perc = round(np.percentile(perc_errors, 50), 2)
            idx_95_perc = round(np.percentile(perc_errors, 95), 2)
            # legend_labels.append(f'{label_percentage} (median={idx_50_perc}%, 95th={idx_95_perc}%)')

        # Configure primary x-axis (timing errors in ms)
        ax1.set_xlabel('Timing Error (ms)', fontsize=20)
        ax1.set_ylabel('CDF', fontsize=20)
        ax1.tick_params(axis='both', labelsize=16)
        ax1.grid(True)
        ax1.set_xlim([-5, 150])
        
        # Configure secondary x-axis (percentage errors)
        ax2.set_xlabel('Percentage Error (%)', fontsize=20)
        ax2.tick_params(axis='x', labelsize=16)
        ax2.set_xlim([-5 / cycle_length_ms * 100, 150 / cycle_length_ms * 100])

        # Set legend
        ax1.legend(legend_labels, fontsize=16)
        plt.tight_layout()
        save_path = f'{save_folder}/CDF_within_{signal_type}_{device}.pdf'
        plt.savefig(save_path)
        print(f'saved {save_path}')
        plt.show()
        plt.close()
        print(f'Plotted CDF for {signal_type} - {device} and saved to {save_path}')

