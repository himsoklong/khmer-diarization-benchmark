# Copyright (c) 2024 Hongji Wang (jijijiang77@gmail.com)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# NOTE (patched locally for the Khmer diarization experiment sandbox):
# these optional frontends (s3prl / whisper_encoder / w2vbert) pull in heavy,
# version-fragile deps (s3prl in particular breaks on modern torchaudio,
# which removed the sox backend). We only use the default 'fbank' frontend
# (CAM++/ResNet embedding models), so make each optional frontend import
# best-effort and fall back to None if it fails, rather than crashing the
# whole package on import.

frontend_class_dict = {
    'fbank': None,
}

try:
    from .s3prl import S3prlFrontend
    frontend_class_dict['s3prl'] = S3prlFrontend
except Exception as e:  # noqa: BLE001
    frontend_class_dict['s3prl'] = None

try:
    from .whisper_encoder import whisper_encoder
    frontend_class_dict['whisper_encoder'] = whisper_encoder
except Exception as e:  # noqa: BLE001
    frontend_class_dict['whisper_encoder'] = None

try:
    from .w2vbert import W2VBertFrontend
    frontend_class_dict['w2vbert'] = W2VBertFrontend
except Exception as e:  # noqa: BLE001
    frontend_class_dict['w2vbert'] = None

try:
    from .tfmel import TFMelFrontend
    frontend_class_dict['tfmel'] = TFMelFrontend
except Exception as e:  # noqa: BLE001
    frontend_class_dict['tfmel'] = None
