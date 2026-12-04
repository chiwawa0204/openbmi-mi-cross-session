import os
import glob
import os.path as op
import argparse
import mne


def parse_args():
    parser = argparse.ArgumentParser("EEG EDF Preprocessing")

    parser.add_argument(
        "--folder_path",
        type=str,
        required=True,
        help="EDF 파일들이 들어있는 폴더 경로"
    )

    parser.add_argument(
        "--save_dir",
        type=str,
        required=True,
        help="전처리된 FIF 파일을 저장할 폴더 경로"
    )

    return parser.parse_args()


def preprocess_edf_files(folder_path, save_dir):
    # 고정 옵션
    sfreq = 250
    l_freq = 0.5
    h_freq = None

    # EDF 파일 찾기
    edf_files = glob.glob(os.path.join(folder_path, "**", "*.EDF"), recursive=True)
    edf_files += glob.glob(os.path.join(folder_path, "**", "*.edf"), recursive=True)

    print("찾은 EDF 파일 개수:", len(edf_files))

    if len(edf_files) == 0:
        raise FileNotFoundError("지정한 폴더에서 EDF 파일을 찾지 못했습니다.")

    # 저장 폴더 생성
    os.makedirs(save_dir, exist_ok=True)

    # EDF 파일 하나씩 전처리 후 저장
    for file_path in edf_files:
        print("\n불러오는 중:", os.path.basename(file_path))

        # 1. Import EDF file
        raw = mne.io.read_raw_edf(file_path, preload=True, verbose=False)

        print("채널 이름:", raw.ch_names)

        # 2. Resampling
        raw.resample(sfreq, npad="auto")

        print("Resampling 완료")

        # 3. Baseline Wander Removal
        raw.filter(
            l_freq=l_freq,
            h_freq=h_freq,
            fir_design="firwin",
            verbose=False
        )

        print("Baseline wander removal 완료")

        # 4. Save preprocessed EEG data
        base_name = op.splitext(op.basename(file_path))[0]
        save_path = op.join(
            save_dir,
            base_name + "_resample_baseline_preprocessed_raw.fif"
        )

        raw.save(save_path, overwrite=True, verbose=False)

        print("저장 완료:", os.path.basename(save_path))

    print("\n모든 EEG 데이터 전처리 및 저장 완료")


if __name__ == "__main__":
    ps = parse_args()

    preprocess_edf_files(
        folder_path=ps.folder_path,
        save_dir=ps.save_dir
    )