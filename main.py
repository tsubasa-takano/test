import cv2
import numpy as np
import random
import sys
import os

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

def create_overlay_image(img1, img2, alpha=0.5):
    """2つの画像を重ね合わせる"""
    # 画像のサイズを確認
    if img1.shape != img2.shape:
        # サイズが異なる場合は、img2をimg1のサイズにリサイズ
        img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]))
    
    # アルファブレンドで重ね合わせ
    overlay = cv2.addWeighted(img1, alpha, img2, 1-alpha, 0)
    return overlay

def create_comparison_image(original, transformed, restored):
    """元画像、変換画像、復元画像を横に並べた比較画像を作成"""
    # 画像の高さを統一
    height = original.shape[0]
    
    # 各画像をリサイズ（必要に応じて）
    if transformed.shape[0] != height:
        transformed = cv2.resize(transformed, (int(transformed.shape[1] * height / transformed.shape[0]), height))
    if restored.shape[0] != height:
        restored = cv2.resize(restored, (int(restored.shape[1] * height / restored.shape[0]), height))
    
    # 画像を横に連結
    comparison = np.hstack([original, transformed, restored])
    return comparison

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
        
        # 誤差を計算（post座標系で比較）
        true_params = (true_tx, true_ty, true_angle, true_scale)
        estimated_params = (est_tx, est_ty, est_angle, est_scale)
        tx_err, ty_err, angle_err, scale_err = calculate_error(true_params, estimated_params, "post")
        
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

def calculate_error(true_params, estimated_params, compare_frame="post"):
    """真の変換パラメータと推定された変換パラメータの誤差を計算
    
    Args:
        true_params: 真の変換パラメータ (post-transformation)
        estimated_params: 推定された変換パラメータ (pre-transformation)
        compare_frame: 比較する座標系 ("post" または "pre")
    """
    tx_true, ty_true, angle_true, scale_true = true_params
    tx_est_pre, ty_est_pre, angle_est, scale_est = estimated_params
    
    if compare_frame == "post":
        # 真値は post。推定値(pre)→post に変換して比較
        A = cv2.getRotationMatrix2D((0,0), angle_true, scale_true)[:, :2]
        tx_est_post, ty_est_post = (A @ np.array([tx_est_pre, ty_est_pre], dtype=np.float64)).tolist()
        tx_error = abs(tx_true - tx_est_post)
        ty_error = abs(ty_true - ty_est_post)
    elif compare_frame == "pre":
        # 逆に真値(post)を pre に変換して比較
        Ainv = cv2.getRotationMatrix2D((0,0), -angle_true, 1.0/scale_true)[:, :2]
        tx_true_pre, ty_true_pre = (Ainv @ np.array([tx_true, ty_true], dtype=np.float64)).tolist()
        tx_error = abs(tx_true_pre - tx_est_pre)
        ty_error = abs(ty_true_pre - ty_est_pre)
    else:
        raise ValueError("compare_frame must be 'post' or 'pre'")
    
    angle_error = abs(angle_true - angle_est)
    scale_error = abs(scale_true - scale_est)
    
    return tx_error, ty_error, angle_error, scale_error


if __name__ == "__main__":
    # コマンドライン引数の処理
    if len(sys.argv) < 2 or len(sys.argv) > 4:
        print("使用方法: python main.py <画像ファイルパス> [モード] [テスト回数]")
        print("例:")
        print("  python main.py mandrill.png")
        print("  python main.py mandrill.png 1")
        print("  python main.py mandrill.png 3 20")
        print("モード:")
        print("  1: 固定パラメータテスト")
        print("  2: ランダムパラメータテスト")
        print("  3: 精度評価テスト")
        print("テスト回数: モード3の場合のみ有効（デフォルト: 10）")
        print("モードを省略した場合は対話式で選択します")
        exit(1)
    
    image_path = sys.argv[1]
    
    # モードの取得（省略可能）
    mode = None
    num_tests = 10  # デフォルト値
    
    if len(sys.argv) >= 3:
        try:
            mode = int(sys.argv[2])
            if mode not in [1, 2, 3]:
                print("モードは1、2、3のいずれかを指定してください")
                exit(1)
            mode = str(mode)
        except ValueError:
            print("モードは数値で指定してください")
            exit(1)
    
    if len(sys.argv) == 4:
        try:
            num_tests = int(sys.argv[3])
            if num_tests <= 0:
                print("テスト回数は正の整数で指定してください")
                exit(1)
        except ValueError:
            print("テスト回数は数値で指定してください")
            exit(1)
    
    # 画像ファイルの存在確認
    if not os.path.exists(image_path):
        print(f"画像ファイル '{image_path}' が見つかりません")
        exit(1)
    
    # 入力画像を読み込み
    img_original = cv2.imread(image_path)
    if img_original is None:
        print(f"画像ファイル '{image_path}' を読み込めません")
        exit(1)
    
    print(f"画像ファイル '{image_path}' を読み込みました")
    print("1つの画像から変換パラメータの推定精度をテストします\n")
    
    # 出力フォルダを作成
    output_dir = "output"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"出力フォルダ '{output_dir}' を作成しました")
    
    # 出力ファイル名のベースを設定（拡張子を除く）
    base_name = os.path.splitext(os.path.basename(image_path))[0]
    
    # モード選択（引数で指定されていない場合は対話式）
    if mode is None:
        mode = input("実行モードを選択してください:\n1. 固定パラメータテスト\n2. ランダムパラメータテスト\n3. 精度評価テスト\n選択 (1-3): ").strip()
        # 対話式でモード3が選択された場合、テスト回数も入力
        if mode == "3":
            num_tests = int(input("テスト回数を入力してください (デフォルト: 10): ") or "10")
    else:
        print(f"モード {mode} で実行します")
        if mode == "1":
            print("固定パラメータテスト")
        elif mode == "2":
            print("ランダムパラメータテスト")
        elif mode == "3":
            print(f"精度評価テスト（{num_tests}回）")
    
    if mode == "1":
        # 固定パラメータでのテスト
        true_tx = 10.5      # X方向の平行移動
        true_ty = -8.2      # Y方向の平行移動  
        true_angle = 15.0   # 回転角度（度）
        true_scale = 1.2    # スケール
        
        print("\n=== 真の変換パラメータ (post-transformation) ===")
        print(f"平行移動 (tx, ty): ({true_tx:.2f}, {true_ty:.2f})")
        print(f"回転角度: {true_angle:.2f}度")
        print(f"スケール: {true_scale:.2f}")
        print()
        
        # 元の画像に変換を適用して変換後の画像を生成
        img_transformed = apply_transformation(img_original, true_tx, true_ty, true_angle, true_scale)
        
        # 変換後の画像を保存
        transformed_filename = os.path.join(output_dir, f"{base_name}-transformed.png")
        cv2.imwrite(transformed_filename, img_transformed)
        print(f"変換後の画像を '{transformed_filename}' として保存しました")
        
        # RIPOCアルゴリズムで変換パラメータを推定
        estimated_tx, estimated_ty, estimated_angle, estimated_scale = ripoc(img_original, img_transformed)
        
        print("=== 推定された変換パラメータ (pre-transformation) ===")
        print(f"平行移動 (tx, ty): ({estimated_tx:.2f}, {estimated_ty:.2f})")
        print(f"回転角度: {estimated_angle:.2f}度") 
        print(f"スケール: {estimated_scale:.2f}")
        print()
        
        # 誤差を計算（post座標系で比較）
        true_params = (true_tx, true_ty, true_angle, true_scale)
        estimated_params = (estimated_tx, estimated_ty, estimated_angle, estimated_scale)
        tx_error, ty_error, angle_error, scale_error = calculate_error(true_params, estimated_params, "post")
        
        # post座標系に変換した推定値も表示
        A = cv2.getRotationMatrix2D((0,0), true_angle, true_scale)[:, :2]
        estimated_tx_post, estimated_ty_post = (A @ np.array([estimated_tx, estimated_ty], dtype=np.float64)).tolist()
        
        print("=== 推定された変換パラメータ (post-transformation) ===")
        print(f"平行移動 (tx, ty): ({estimated_tx_post:.2f}, {estimated_ty_post:.2f})")
        print(f"回転角度: {estimated_angle:.2f}度") 
        print(f"スケール: {estimated_scale:.2f}")
        print()
        
        print("=== 誤差 (post座標系で比較) ===")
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
        restored_filename = os.path.join(output_dir, f"{base_name}-restored.png")
        cv2.imwrite(restored_filename, img_restored)
        print(f"復元画像を '{restored_filename}' として保存しました")
        
        # 重ね合わせ画像を作成・保存
        overlay_original_restored = create_overlay_image(img_original, img_restored)
        overlay_filename = os.path.join(output_dir, f"{base_name}-overlay.png")
        cv2.imwrite(overlay_filename, overlay_original_restored)
        print(f"重ね合わせ画像（元画像+復元画像）を '{overlay_filename}' として保存しました")
        
        # 比較画像を作成・保存
        comparison_image = create_comparison_image(img_original, img_transformed, img_restored)
        comparison_filename = os.path.join(output_dir, f"{base_name}-comparison.png")
        cv2.imwrite(comparison_filename, comparison_image)
        print(f"比較画像（元画像|変換画像|復元画像）を '{comparison_filename}' として保存しました")
        
    elif mode == "2":
        # ランダムパラメータでのテスト
        true_tx, true_ty, true_angle, true_scale = generate_random_params()
        
        print("\n=== ランダムに生成された変換パラメータ (post-transformation) ===")
        print(f"平行移動 (tx, ty): ({true_tx:.2f}, {true_ty:.2f})")
        print(f"回転角度: {true_angle:.2f}度")
        print(f"スケール: {true_scale:.2f}")
        print()
        
        # 変換を適用
        img_transformed = apply_transformation(img_original, true_tx, true_ty, true_angle, true_scale)
        transformed_filename = os.path.join(output_dir, f"{base_name}-transformed.png")
        cv2.imwrite(transformed_filename, img_transformed)
        print(f"変換後の画像を '{transformed_filename}' として保存しました")
        
        # パラメータを推定
        estimated_tx, estimated_ty, estimated_angle, estimated_scale = ripoc(img_original, img_transformed)

        print("=== 推定された変換パラメータ (pre-transformation) ===")
        print(f"平行移動 (tx, ty): ({estimated_tx:.2f}, {estimated_ty:.2f})")
        print(f"回転角度: {estimated_angle:.2f}度") 
        print(f"スケール: {estimated_scale:.2f}")
        print()
        
        # 誤差を計算（post座標系で比較）
        true_params = (true_tx, true_ty, true_angle, true_scale)
        estimated_params = (estimated_tx, estimated_ty, estimated_angle, estimated_scale)
        tx_error, ty_error, angle_error, scale_error = calculate_error(true_params, estimated_params, "post")
        
        # post座標系に変換した推定値も表示
        A = cv2.getRotationMatrix2D((0,0), true_angle, true_scale)[:, :2]
        estimated_tx_post, estimated_ty_post = (A @ np.array([estimated_tx, estimated_ty], dtype=np.float64)).tolist()
        
        print("=== 推定された変換パラメータ (post-transformation) ===")
        print(f"平行移動 (tx, ty): ({estimated_tx_post:.2f}, {estimated_ty_post:.2f})")
        print(f"回転角度: {estimated_angle:.2f}度") 
        print(f"スケール: {estimated_scale:.2f}")
        print()
        
        print("=== 誤差 (post座標系で比較) ===")
        print(f"平行移動誤差 (tx): {tx_error:.2f} ピクセル")
        print(f"平行移動誤差 (ty): {ty_error:.2f} ピクセル")
        print(f"回転角度誤差: {angle_error:.2f} 度")
        print(f"スケール誤差: {scale_error:.4f}")
        print()
        
        # 復元画像を作成
        h, w, ch = img_original.shape
        M = cv2.getRotationMatrix2D((w/2,h/2), -estimated_angle, 1.0/estimated_scale)
        M[0][2] -= estimated_tx
        M[1][2] -= estimated_ty
        
        img_restored = cv2.warpAffine(img_transformed, M, (w, h))
        restored_filename = os.path.join(output_dir, f"{base_name}-restored.png")
        cv2.imwrite(restored_filename, img_restored)
        print(f"復元画像を '{restored_filename}' として保存しました")
        
        # 重ね合わせ画像を作成・保存
        overlay_original_restored = create_overlay_image(img_original, img_restored)
        overlay_filename = os.path.join(output_dir, f"{base_name}-overlay.png")
        cv2.imwrite(overlay_filename, overlay_original_restored)
        print(f"重ね合わせ画像（元画像+復元画像）を '{overlay_filename}' として保存しました")
        
        # 比較画像を作成・保存
        comparison_image = create_comparison_image(img_original, img_transformed, img_restored)
        comparison_filename = os.path.join(output_dir, f"{base_name}-comparison.png")
        cv2.imwrite(comparison_filename, comparison_image)
        print(f"比較画像（元画像|変換画像|復元画像）を '{comparison_filename}' として保存しました")
        
    elif mode == "3":
        # 精度評価テスト
        test_accuracy(img_original, num_tests)
        
    else:
        print("無効な選択です。1-3を選択してください。")
