import numpy as np

from src.skin import SKIN_MIN, is_shirt, skin_ratio


def _kp():
    kp = np.zeros((17, 3))
    kp[5] = (60, 40, 0.9)      # vai trai (ben phai anh khi nhin thang)
    kp[6] = (140, 40, 0.9)
    kp[11] = (75, 160, 0.9)    # hong
    kp[12] = (125, 160, 0.9)
    return kp


def _img(bgr):
    im = np.zeros((200, 200, 3), np.uint8)
    im[:] = (30, 30, 30)
    im[40:170, 50:150] = bgr
    return im


def test_bare_torso_is_skin():
    r = skin_ratio(_img((120, 150, 200)), _kp())        # mau da (BGR)
    assert r is not None and r > 0.9 and not is_shirt(_img((120, 150, 200)), _kp())


def test_dark_shirt():
    r = skin_ratio(_img((70, 70, 70)), _kp())           # ao xam dam
    assert r is not None and r < SKIN_MIN and is_shirt(_img((70, 70, 70)), _kp())


def test_unmeasurable_is_not_shirt():
    kp = _kp()
    kp[5, 2] = 0.1                                      # khong thay vai
    assert skin_ratio(_img((70, 70, 70)), kp) is None
    assert not is_shirt(_img((70, 70, 70)), kp)         # khong do duoc -> khong loai
    assert not is_shirt(_img((70, 70, 70)), None)
