import os
import setuptools
import torch.utils.cpp_extension as torch_cpp_ext

root = os.path.dirname(os.path.abspath(__file__))

ext_modules = []
ext_modules.append(
    torch_cpp_ext.CUDAExtension("llm265.ops", [
        'pytorch_nvenc/csrc/bind.cpp',    
        'pytorch_nvenc/csrc/encode.cpp',
        'pytorch_nvenc/csrc/decode.cpp',
        os.path.join(root, 'vendor/Video_Codec_SDK_12.1.14/Samples/NvCodec/NvEncoder/NvEncoder.cpp'),
        os.path.join(root, 'vendor/Video_Codec_SDK_12.1.14/Samples/NvCodec/NvEncoder/NvEncoderCuda.cpp'),
        os.path.join(root, 'vendor/Video_Codec_SDK_12.1.14/Samples/NvCodec/NvEncoder/NvEncoderOutputInVidMemCuda.cpp'),
        os.path.join(root, 'vendor/Video_Codec_SDK_12.1.14/Samples/NvCodec/NvDecoder/NvDecoder.cpp'),
    ],
    include_dirs=[
        os.path.join(root, "pytorch_nvenc/csrc"),
        os.path.join(root, "vendor/Video_Codec_SDK_12.1.14/Samples/Utils"),
        os.path.join(root, "vendor/Video_Codec_SDK_12.1.14/Samples/NvCodec"),
        os.path.join(root, "vendor/Video_Codec_SDK_12.1.14/Interface"),
        "/usr/local/cuda/include/",
    ],
    library_dirs=[
        "vendor/Video_Codec_SDK_12.1.14/Lib/linux/stubs/x86_64",
        "/usr/local/cuda/lib64/stubs",
    ],
    libraries=['nvcuvid', 'nvidia-encode', 'cuda'],
    extra_compile_args=['-std=c++17', '-w']
))

# Add fast hadamard transform extension
ext_modules.append(
    torch_cpp_ext.CUDAExtension("fast_hadamard_transform_cuda", [
        'fast-hadamard-transform/csrc/fast_hadamard_transform.cpp',
        'fast-hadamard-transform/csrc/fast_hadamard_transform_cuda.cu',
    ],
    include_dirs=[
        'fast-hadamard-transform/csrc',
    ],
    extra_compile_args={
        'cxx': ['-std=c++17'],
        'nvcc': ['-std=c++17', '--expt-relaxed-constexpr']
    }
))

setuptools.setup(
    ext_modules=ext_modules,
    cmdclass={"build_ext": torch_cpp_ext.BuildExtension},
)