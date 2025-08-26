import cv2
import numpy as np
import random

def ripoc(a, b, m = None):
    g_a = np.asarray(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), 'float')
    g_b = np.asarray(cv2.cvtColor(b, cv2.COLOR_BGR2GRAY), 'float')

    h, w = g_a.shape
    hy = np.hanning(h)
    hx = np.hanning(w)
    hw = hy.reshape(h, 1)*hx
    
    f_a = np.fft.fftshift(np.log(np.abs(np.fft.fft2(g_a*hw))))
    f_b = np.fft.fftshift(np.log(np.abs(np.fft.fft2(g_b*hw))))

    if not m:
        l = np.sqrt(w*w + h*h)
        m = l/np.log(l)

    center = (w/2, h/2)
    flags = cv2.INTER_LANCZOS4 + cv2.WARP_POLAR_LOG
    p_a = cv2.warpPolar(f_a, (w, h), center, m, flags)
    p_b = cv2.warpPolar(f_b, (w, h), center, m, flags)
    (x, y), e = cv2.phaseCorrelate(p_a, p_b, hw)

    angle = y*360/h
    scale = (np.e)**(x/m)
    M = cv2.getRotationMatrix2D(center, angle, scale)
    t_b = cv2.warpAffine((g_b), M, (w, h))
    (x, y), e = cv2.phaseCorrelate(g_a, t_b)

    return x, y, -angle, 1.0/scale

def apply_transformation(img, tx, ty, angle, scale):
    """画像に平行移動、回転、スケールを適用"""
    h, w = img.shape[:2]
    center = (w/2, h/2)
    
    # 回転とスケールの変換行列を作成
    M = cv2.getRotationMatrix2D(center, angle, scale)
    
    # 平行移動を追加
    M[0][2] += tx
    M[1][2] += ty
    
    # 変換を適用
    transformed = cv2.warpAffine(img, M, (w, h))
    return transformed

def generate_random_params():
    """ランダムな変換パラメータを生成"""
    tx = random.uniform(-20, 20)      # -20から20ピクセルの平行移動
    ty = random.uniform(-20, 20)      # -20から20ピクセルの平行移動
    angle = random.uniform(-30, 30)   # -30から30度の回転
    scale = random.uniform(0.8, 1.3)  # 0.8から1.3倍のスケール
    return tx, ty, angle, scale

def test_accuracy(img, num_tests=10):
    """複数回のテストで精度を評価"""
    print(f"=== {num_tests}回のランダムテストを実行 ===")
    
    tx_errors = []
    ty_errors = []
    angle_errors = []
    scale_errors = []
    
    for i in range(num_tests):
        # ランダムな変換パラメータを生成
        true_tx, true_ty, true_angle, true_scale = generate_random_params()
        
        # 変換を適用
        img_transformed = apply_transformation(img, true_tx, true_ty, true_angle, true_scale)
        
        # パラメータを推定
        est_tx, est_ty, est_angle, est_scale = ripoc(img, img_transformed)
        
        # 誤差を計算
        true_params = (true_tx, true_ty, true_angle, true_scale)
        estimated_params = (est_tx, est_ty, est_angle, est_scale)
        tx_err, ty_err, angle_err, scale_err = calculate_error(true_params, estimated_params)
        
        tx_errors.append(tx_err)
        ty_errors.append(ty_err)
        angle_errors.append(angle_err)
        scale_errors.append(scale_err)
        
        print(f"テスト {i+1:2d}: tx誤差={tx_err:5.2f}, ty誤差={ty_err:5.2f}, "
              f"角度誤差={angle_err:5.2f}, スケール誤差={scale_err:6.4f}")
    
    # 統計を計算
    print(f"\n=== 統計結果 ===")
    print(f"平行移動誤差 (tx): 平均={np.mean(tx_errors):.2f}, 標準偏差={np.std(tx_errors):.2f}")
    print(f"平行移動誤差 (ty): 平均={np.mean(ty_errors):.2f}, 標準偏差={np.std(ty_errors):.2f}")
    print(f"回転角度誤差: 平均={np.mean(angle_errors):.2f}, 標準偏差={np.std(angle_errors):.2f}")
    print(f"スケール誤差: 平均={np.mean(scale_errors):.4f}, 標準偏差={np.std(scale_errors):.4f}")

def calculate_error(true_params, estimated_params):
    """真の変換パラメータと推定された変換パラメータの誤差を計算"""
    tx_true, ty_true, angle_true, scale_true = true_params
    tx_est, ty_est, angle_est, scale_est = estimated_params
    
    tx_error = abs(tx_true - tx_est)
    ty_error = abs(ty_true - ty_est)
    angle_error = abs(angle_true - angle_est)
    scale_error = abs(scale_true - scale_est)
    
    return tx_error, ty_error, angle_error, scale_error


if __name__ == "__main__":
    # 入力画像を読み込み
    img_original = cv2.imread("mandrill.png")
    if img_original is None:
        print("画像ファイル 'mandrill.png' が見つかりません")
        exit(1)
    
    print("1つの画像から変換パラメータの推定精度をテストします\n")
    
    # モード選択
    mode = input("実行モードを選択してください:\n1. 固定パラメータテスト\n2. ランダムパラメータテスト\n3. 精度評価テスト\n選択 (1-3): ").strip()
    
    if mode == "1":
        # 固定パラメータでのテスト
        true_tx = 10.5      # X方向の平行移動
        true_ty = -8.2      # Y方向の平行移動  
        true_angle = 15.0   # 回転角度（度）
        true_scale = 1.2    # スケール
        
        print("\n=== 真の変換パラメータ ===")
        print(f"平行移動 (tx, ty): ({true_tx:.2f}, {true_ty:.2f})")
        print(f"回転角度: {true_angle:.2f}度")
        print(f"スケール: {true_scale:.2f}")
        print()
        
        # 元の画像に変換を適用して変換後の画像を生成
        img_transformed = apply_transformation(img_original, true_tx, true_ty, true_angle, true_scale)
        
        # 変換後の画像を保存
        cv2.imwrite("mandrill-transformed.png", img_transformed)
        print("変換後の画像を 'mandrill-transformed.png' として保存しました")
        
        # RIPOCアルゴリズムで変換パラメータを推定
        estimated_tx, estimated_ty, estimated_angle, estimated_scale = ripoc(img_original, img_transformed)
        
        print("=== 推定された変換パラメータ ===")
        print(f"平行移動 (tx, ty): ({estimated_tx:.2f}, {estimated_ty:.2f})")
        print(f"回転角度: {estimated_angle:.2f}度") 
        print(f"スケール: {estimated_scale:.2f}")
        print()
        
        # 誤差を計算
        true_params = (true_tx, true_ty, true_angle, true_scale)
        estimated_params = (estimated_tx, estimated_ty, estimated_angle, estimated_scale)
        tx_error, ty_error, angle_error, scale_error = calculate_error(true_params, estimated_params)
        
        print("=== 誤差 ===")
        print(f"平行移動誤差 (tx): {tx_error:.2f} ピクセル")
        print(f"平行移動誤差 (ty): {ty_error:.2f} ピクセル")
        print(f"回転角度誤差: {angle_error:.2f} 度")
        print(f"スケール誤差: {scale_error:.4f}")
        print()
        
        # 推定されたパラメータで逆変換を適用して復元画像を生成
        h, w, ch = img_original.shape
        M = cv2.getRotationMatrix2D((w/2,h/2), -estimated_angle, 1.0/estimated_scale)
        M[0][2] -= estimated_tx
        M[1][2] -= estimated_ty
        
        img_restored = cv2.warpAffine(img_transformed, M, (w, h))
        cv2.imwrite("mandrill-restored.png", img_restored)
        print("復元画像を 'mandrill-restored.png' として保存しました")
        
    elif mode == "2":
        # ランダムパラメータでのテスト
        true_tx, true_ty, true_angle, true_scale = generate_random_params()
        
        print("\n=== ランダムに生成された変換パラメータ ===")
        print(f"平行移動 (tx, ty): ({true_tx:.2f}, {true_ty:.2f})")
        print(f"回転角度: {true_angle:.2f}度")
        print(f"スケール: {true_scale:.2f}")
        print()
        
        # 変換を適用
        img_transformed = apply_transformation(img_original, true_tx, true_ty, true_angle, true_scale)
        cv2.imwrite("mandrill-transformed.png", img_transformed)
        
        # パラメータを推定
        estimated_tx, estimated_ty, estimated_angle, estimated_scale = ripoc(img_original, img_transformed)

        print("=== 推定された変換パラメータ ===")
        print(f"平行移動 (tx, ty): ({estimated_tx:.2f}, {estimated_ty:.2f})")
        print(f"回転角度: {estimated_angle:.2f}度") 
        print(f"スケール: {estimated_scale:.2f}")
        print()
        
        # 誤差を計算
        true_params = (true_tx, true_ty, true_angle, true_scale)
        estimated_params = (estimated_tx, estimated_ty, estimated_angle, estimated_scale)
        tx_error, ty_error, angle_error, scale_error = calculate_error(true_params, estimated_params)
        
        print("=== 誤差 ===")
        print(f"平行移動誤差 (tx): {tx_error:.2f} ピクセル")
        print(f"平行移動誤差 (ty): {ty_error:.2f} ピクセル")
        print(f"回転角度誤差: {angle_error:.2f} 度")
        print(f"スケール誤差: {scale_error:.4f}")
        
    elif mode == "3":
        # 精度評価テスト
        num_tests = int(input("テスト回数を入力してください (デフォルト: 10): ") or "10")
        test_accuracy(img_original, num_tests)
        
    else:
        print("無効な選択です。1-3を選択してください。")
