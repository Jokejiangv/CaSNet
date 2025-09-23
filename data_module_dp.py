import torch
import soundfile as sf
from typing import Union
from pathlib import Path
import numpy as np
import random
import pytorch_lightning as pl
import torch.utils
import os
import torch.utils.data
import glob
import yaml
from typing import List
import librosa

class Dataset(torch.utils.data.Dataset):
    def __init__(self,  data_tgt_dir: Union[str, Path], is_train: bool, cut_len: int = 16000 * 4):

        self.is_train = is_train
        self.cut_len = cut_len
        self.data_tgt_dir = Path(data_tgt_dir)
        self.speech_names=self.get_names()


    def get_names(self):
        speech_scenario_list=os.listdir(self.data_tgt_dir)
        speech_names=[]
        for i in speech_scenario_list:
            static_path = os.path.join(self.data_tgt_dir, i, 'static')
            flac_files = glob.glob(os.path.join(static_path, '**', '*.wav'), recursive=True)
            for file_path in flac_files:
                speech_names.append(file_path)
        

        return speech_names





    
    def normalize_src_tgt(self, src, tgt, eps=1e-8):
        # use reference channel (first channel) to normalize all channel
        # src: [num_mics, T], tgt: [num_mics, T]
        norm_factor = src[0, :].std() + eps
        src = src / norm_factor
        tgt = tgt / norm_factor
        return src, tgt

    def load_wav(self, path):
        wav, sr = sf.read(path, dtype='float32')
        assert sr == 16000

        if wav.ndim == 1:
            return wav[None, :]
        elif wav.ndim == 2:
            return wav.T
        else:
            raise ValueError('wav ndim > 2')
    # def load_path(self,speech_name,noise_name,channel_index):
    #     speech_list=[]
    #     noise_list=[]
    #     for i in range(len(channel_index)):
    #         speech_path=speech_name+f'_CH{channel_index[i]}.flac'
    #         noise_path=noise_name+f'_CH{channel_index[i]}.flac'
    #         speech, samplerate = sf.read(speech_path)
    #         noise, samplerate = sf.read(noise_path)
    #         speech = speech.astype(np.float32)
    #         noise = noise.astype(np.float32)
    #         speech_len=len(speech)
    #         noise_len=len(noise)
    #         wav_start = random.randint(0, noise_len - speech_len)
    #         noise=noise[wav_start:(wav_start+speech_len)]
    #         speech_list.append(speech)
    #         noise_list.append(noise)
    #     tgt= np.array(speech_list)
    #     noi= np.array(noise_list)
    #     # scale noises to SNR
    #     snr_db = random.uniform(*self.snr_range)
    #     speech_power = (tgt ** 2).mean()
    #     snr_linear = 10 ** (snr_db / 10)
    #     noise_power = speech_power / snr_linear
    #     noise_factor = 1 / sum(noi).std() * np.sqrt(noise_power)
    #     noi=noi * noise_factor
    #     src=noi+tgt
    #     return src,tgt,samplerate,snr_db

    def __len__(self):
        return len(self.speech_names)

    def __getitem__(self, idx):
        tgt_path = self.speech_names[idx]
        # tgt_path = speech_name.replace("RealMAN", "MyRealMAN")+'.wav'
        # src_path = speech_name.replace("RealMAN", "MyRealMAN").replace("ma_speech", "ma_noisy")+'.wav'

        src_path=tgt_path.replace('dp_speech','ma_noisy')
        src=self.load_wav(src_path)
        tgt=self.load_wav(tgt_path)

        length = src.shape[-1]
        try:
            assert length == tgt.shape[-1]
        except AssertionError as e:

            print(tgt_path)

        if not self.is_train:
            tgt = tgt[0]  # [length,], reference
            src, tgt = self.normalize_src_tgt(src, tgt)
            return src, tgt, length,length

        # randomly permute the channel index
        # indices = torch.randperm(src.shape[0]).numpy()
        # src = src[indices]
        # tgt = tgt[indices]
        tgt = tgt[0]  # [length,], reference

        if length < self.cut_len:
            src = np.pad(src, ((0, 0), (0, self.cut_len - length)), mode='wrap')
            tgt = np.pad(tgt, (0, self.cut_len - length), mode='wrap')
        else:
            # randomly cut segment
            wav_start = random.randint(0, length - self.cut_len)
            src = src[:, wav_start: wav_start + self.cut_len]
            tgt = tgt[wav_start: wav_start + self.cut_len]
        
        src, tgt = self.normalize_src_tgt(src, tgt)
        length = self.cut_len
        return src, tgt, length,length


class DataModule(pl.LightningDataModule):
    def __init__(
        self, 
        train_tgt_dir,
        val_tgt_dir,
        test_tgt_dir,
        batch_size, 
        cut_len, 
        num_workers,
    ):
        super().__init__()

        self.train_tgt_dir = train_tgt_dir
        self.val_tgt_dir = val_tgt_dir
        self.test_tgt_dir = test_tgt_dir

        self.batch_size = batch_size
        self.cut_len = cut_len
        self.num_workers = num_workers

    def setup(self, stage=None):
        if stage == 'fit' or stage is None:
            self.train_dataset = Dataset( self.train_tgt_dir, is_train=True, cut_len=self.cut_len)
            self.val_dataset = Dataset(self.val_tgt_dir, is_train=False, cut_len=self.cut_len)
        if stage == 'test' or stage is None:
            self.test_dataset = Dataset( self.test_tgt_dir, is_train=False, cut_len=self.cut_len)

    def train_dataloader(self):
        return torch.utils.data.DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=True, num_workers=self.num_workers)

    def val_dataloader(self):
        return torch.utils.data.DataLoader(self.val_dataset, batch_size=1, shuffle=False)

    def test_dataloader(self):
        return torch.utils.data.DataLoader(self.test_dataset, batch_size=1, shuffle=False)