#include <fstream>
#include <iostream>
#include <iomanip>
#include <memory>
#include <chrono>
#include <thread>
#include <cuda.h>
#include "../Utils/NvCodecUtils.h"
#include "NvEncoder/NvEncoderCuda.h"
#include "NvEncoder/NvEncoderOutputInVidMemCuda.h"
#include "../Utils/Logger.h"
#include "../Utils/NvEncoderCLIOptions.h"

simplelogger::Logger *logger = simplelogger::LoggerFactory::CreateConsoleLogger();

// This class allocates CUStream.
// It also sets the input and output CUDA stream in the driver, which will be used for pipelining
// pre and post processing CUDA tasks
class NvCUStream
{
public:
	NvCUStream(CUcontext cuDevice, int cuStreamType, std::unique_ptr<NvEncoderOutputInVidMemCuda> &pEnc)
	{
		device = cuDevice;
		CUDA_DRVAPI_CALL(cuCtxPushCurrent(device));

		// Create CUDA streams
		if (cuStreamType == 1)
		{
			ck(cuStreamCreate(&inputStream, CU_STREAM_DEFAULT));
			outputStream = inputStream;
		}
		else if (cuStreamType == 2)
		{
			ck(cuStreamCreate(&inputStream, CU_STREAM_DEFAULT));
			ck(cuStreamCreate(&outputStream, CU_STREAM_DEFAULT));
		}

		CUDA_DRVAPI_CALL(cuCtxPopCurrent(NULL));

		// Set input and output CUDA streams in driver
		pEnc->SetIOCudaStreams((NV_ENC_CUSTREAM_PTR)&inputStream, (NV_ENC_CUSTREAM_PTR)&outputStream);
	}

	~NvCUStream()
	{
		ck(cuCtxPushCurrent(device));

		if (inputStream == outputStream)
		{
			if (inputStream != NULL)
				ck(cuStreamDestroy(inputStream));
		}
		else
		{
			if (inputStream != NULL)
				ck(cuStreamDestroy(inputStream));

			if (outputStream != NULL)
				ck(cuStreamDestroy(outputStream));
		}

		ck(cuCtxPopCurrent(NULL));
	}

	CUstream GetOutputCUStream() { return outputStream; };
	CUstream GetInputCUStream() { return inputStream; };

private:
	CUcontext device;
	CUstream inputStream = NULL, outputStream = NULL;
};

void ShowEncoderCapability()
{
    ck(cuInit(0));
    int nGpu = 0;
    ck(cuDeviceGetCount(&nGpu));
    std::cout << "Encoder Capability" << std::endl << std::endl;
    for (int iGpu = 0; iGpu < nGpu; iGpu++) {
        CUdevice cuDevice = 0;
        ck(cuDeviceGet(&cuDevice, iGpu));
        char szDeviceName[80];
        ck(cuDeviceGetName(szDeviceName, sizeof(szDeviceName), cuDevice));
        CUcontext cuContext = NULL;
        ck(cuCtxCreate(&cuContext, 0, cuDevice));
        NvEncoderCuda enc(cuContext, 1280, 720, NV_ENC_BUFFER_FORMAT_NV12);

        std::cout << "GPU " << iGpu << " - " << szDeviceName << std::endl << std::endl;
        std::cout << "\tH264:\t\t" << "  " <<
            (enc.GetCapabilityValue(NV_ENC_CODEC_H264_GUID,
            NV_ENC_CAPS_SUPPORTED_RATECONTROL_MODES) ? "yes" : "no") << std::endl <<
            "\tH264_444:\t" << "  " <<
            (enc.GetCapabilityValue(NV_ENC_CODEC_H264_GUID,
            NV_ENC_CAPS_SUPPORT_YUV444_ENCODE) ? "yes" : "no") << std::endl <<
            "\tH264_ME:\t" << "  " <<
            (enc.GetCapabilityValue(NV_ENC_CODEC_H264_GUID,
            NV_ENC_CAPS_SUPPORT_MEONLY_MODE) ? "yes" : "no") << std::endl <<
            "\tH264_WxH:\t" << "  " <<
            (enc.GetCapabilityValue(NV_ENC_CODEC_H264_GUID,
            NV_ENC_CAPS_WIDTH_MAX)) << "*" <<
            (enc.GetCapabilityValue(NV_ENC_CODEC_H264_GUID, NV_ENC_CAPS_HEIGHT_MAX)) << std::endl <<
            "\tHEVC:\t\t" << "  " <<
            (enc.GetCapabilityValue(NV_ENC_CODEC_HEVC_GUID,
            NV_ENC_CAPS_SUPPORTED_RATECONTROL_MODES) ? "yes" : "no") << std::endl <<
            "\tHEVC_Main10:\t" << "  " <<
            (enc.GetCapabilityValue(NV_ENC_CODEC_HEVC_GUID,
            NV_ENC_CAPS_SUPPORT_10BIT_ENCODE) ? "yes" : "no") << std::endl <<
            "\tHEVC_Lossless:\t" << "  " <<
            (enc.GetCapabilityValue(NV_ENC_CODEC_HEVC_GUID,
            NV_ENC_CAPS_SUPPORT_LOSSLESS_ENCODE) ? "yes" : "no") << std::endl <<
            "\tHEVC_SAO:\t" << "  " <<
            (enc.GetCapabilityValue(NV_ENC_CODEC_HEVC_GUID,
            NV_ENC_CAPS_SUPPORT_SAO) ? "yes" : "no") << std::endl <<
            "\tHEVC_444:\t" << "  " <<
            (enc.GetCapabilityValue(NV_ENC_CODEC_HEVC_GUID,
            NV_ENC_CAPS_SUPPORT_YUV444_ENCODE) ? "yes" : "no") << std::endl <<
            "\tHEVC_ME:\t" << "  " <<
            (enc.GetCapabilityValue(NV_ENC_CODEC_HEVC_GUID,
            NV_ENC_CAPS_SUPPORT_MEONLY_MODE) ? "yes" : "no") << std::endl <<
            "\tHEVC_WxH:\t" << "  " <<
            (enc.GetCapabilityValue(NV_ENC_CODEC_HEVC_GUID,
            NV_ENC_CAPS_WIDTH_MAX)) << "*" <<
            (enc.GetCapabilityValue(NV_ENC_CODEC_HEVC_GUID, NV_ENC_CAPS_HEIGHT_MAX)) << std::endl <<
            "\tAV1:\t\t" << "  " <<
            (enc.GetCapabilityValue(NV_ENC_CODEC_AV1_GUID,
            NV_ENC_CAPS_SUPPORTED_RATECONTROL_MODES) ? "yes" : "no") << std::endl <<
            "\tAV1_444:\t" << "  " <<
            (enc.GetCapabilityValue(NV_ENC_CODEC_AV1_GUID,
            NV_ENC_CAPS_SUPPORT_YUV444_ENCODE) ? "yes" : "no") << std::endl <<
            "\tAV1_WxH:\t" << "  " <<
            (enc.GetCapabilityValue(NV_ENC_CODEC_AV1_GUID,
            NV_ENC_CAPS_WIDTH_MAX)) << "*" <<
            (enc.GetCapabilityValue(NV_ENC_CODEC_AV1_GUID, NV_ENC_CAPS_HEIGHT_MAX)) << std::endl;

        std::cout << std::endl;

        enc.DestroyEncoder();
        ck(cuCtxDestroy(cuContext));
	}
}

void ShowHelpAndExit(const char *szBadOption = NULL)
{
	bool bThrowError = false;
	std::ostringstream oss;
	if (szBadOption)
	{
		bThrowError = true;
		oss << "Error parsing \"" << szBadOption << "\"" << std::endl;
	}
	oss << "Options:" << std::endl
		<< "-i               Input file path" << std::endl
		<< "-s               Input resolution in this form: WxH" << std::endl
		<< "-if              Input format: iyuv nv12 yuv444 p010 yuv444p16 bgra bgra10 ayuv abgr abgr10" << std::endl
		<< "-gpu             Ordinal of GPU to use" << std::endl
		<< "-cuStreamType    Use CU stream for pre and post processing when outputInVidMem is set to 1" << std::endl
		<< "-nthreads		 Number of encoding threads to use" << std::endl
		<< "                 CRC of encoded frames will be computed and dumped to file with suffix '_crc.txt' added" << std::endl
		<< "                 to file specified by -o option " << std::endl
		<< "                 0 : both pre and post processing are on NULL CUDA stream" << std::endl
		<< "                 1 : both pre and post processing are on SAME CUDA stream" << std::endl
		<< "                 2 : both pre and post processing are on DIFFERENT CUDA stream" << std::endl
		;
	oss << NvEncoderInitParam().GetHelpMessage() << std::endl;
	if (bThrowError)
	{
		throw std::invalid_argument(oss.str());
	}
	else
	{
		std::cout << oss.str();
		ShowEncoderCapability();
		exit(0);
	}
}

void ParseCommandLine(int argc, char *argv[], char *szInputFileName, int &nWidth, int &nHeight,
	NV_ENC_BUFFER_FORMAT &eFormat, NvEncoderInitParam &initParam, int &iGpu,
	int32_t &cuStreamType, int &nThreads)
{
	std::ostringstream oss;
	int i;
	for (i = 1; i < argc; i++)
	{
		if (!_stricmp(argv[i], "-h"))
		{
			ShowHelpAndExit();
		}
		if (!_stricmp(argv[i], "-i"))
		{
			if (++i == argc)
			{
				ShowHelpAndExit("-i");
			}
			sprintf(szInputFileName, "%s", argv[i]);
			continue;
		}
		if (!_stricmp(argv[i], "-s"))
		{
			if (++i == argc || 2 != sscanf(argv[i], "%dx%d", &nWidth, &nHeight))
			{
				ShowHelpAndExit("-s");
			}
			continue;
		}
		std::vector<std::string> vszFileFormatName =
		{
			"iyuv", "nv12", "yv12", "yuv444", "p010", "yuv444p16", "bgra", "bgra10", "ayuv", "abgr", "abgr10"
		};
		NV_ENC_BUFFER_FORMAT aFormat[] =
		{
			NV_ENC_BUFFER_FORMAT_IYUV,
			NV_ENC_BUFFER_FORMAT_NV12,
			NV_ENC_BUFFER_FORMAT_YV12,
			NV_ENC_BUFFER_FORMAT_YUV444,
			NV_ENC_BUFFER_FORMAT_YUV420_10BIT,
			NV_ENC_BUFFER_FORMAT_YUV444_10BIT,
			NV_ENC_BUFFER_FORMAT_ARGB,
			NV_ENC_BUFFER_FORMAT_ARGB10,
			NV_ENC_BUFFER_FORMAT_AYUV,
			NV_ENC_BUFFER_FORMAT_ABGR,
			NV_ENC_BUFFER_FORMAT_ABGR10,
		};
		if (!_stricmp(argv[i], "-if"))
		{
			if (++i == argc) {
				ShowHelpAndExit("-if");
			}
			auto it = std::find(vszFileFormatName.begin(), vszFileFormatName.end(), argv[i]);
			if (it == vszFileFormatName.end())
			{
				ShowHelpAndExit("-if");
			}
			eFormat = aFormat[it - vszFileFormatName.begin()];
			continue;
		}
		if (!_stricmp(argv[i], "-gpu"))
		{
			if (++i == argc)
			{
				ShowHelpAndExit("-gpu");
			}
			iGpu = atoi(argv[i]);
			continue;
		}
		if (!_stricmp(argv[i], "-cuStreamType"))
		{
			if (++i == argc)
			{
				ShowHelpAndExit("-cuStreamType");
			}
			cuStreamType = atoi(argv[i]);
			continue;
		}
		if (!_stricmp(argv[i], "-nthreads"))
		{
			if (++i == argc)
			{
				ShowHelpAndExit("-nthreads");
			}
			nThreads = atoi(argv[i]);
			continue;
		}

		// Regard as encoder parameter
		if (argv[i][0] != '-')
		{
			ShowHelpAndExit(argv[i]);
		}
		oss << argv[i] << " ";
		while (i + 1 < argc && argv[i + 1][0] != '-')
		{
			oss << argv[++i] << " ";
		}
	}
	initParam = NvEncoderInitParam(oss.str().c_str());
}

template<class EncoderClass>
void InitializeEncoder(EncoderClass &pEnc, NvEncoderInitParam encodeCLIOptions, NV_ENC_BUFFER_FORMAT eFormat)
{
	NV_ENC_INITIALIZE_PARAMS initializeParams = { NV_ENC_INITIALIZE_PARAMS_VER };
	NV_ENC_CONFIG encodeConfig = { NV_ENC_CONFIG_VER };

	initializeParams.encodeConfig = &encodeConfig;
	pEnc->CreateDefaultEncoderParams(&initializeParams, encodeCLIOptions.GetEncodeGUID(), encodeCLIOptions.GetPresetGUID(), encodeCLIOptions.GetTuningInfo());
	encodeCLIOptions.SetInitParams(&initializeParams, eFormat);

	pEnc->CreateEncoder(&initializeParams);
}

void EncodeCudaOpInVidMem(int nWidth, int nHeight, NV_ENC_BUFFER_FORMAT eFormat, NvEncoderInitParam encodeCLIOptions, CUcontext cuContext, std::ifstream &fpIn, int32_t cuStreamType)
{
	std::unique_ptr<NvEncoderOutputInVidMemCuda> pEnc(new NvEncoderOutputInVidMemCuda(cuContext, nWidth, nHeight, eFormat));

	InitializeEncoder(pEnc, encodeCLIOptions, eFormat);

	int nFrameSize = pEnc->GetFrameSize();
	bool bUseCUStream = cuStreamType != -1 ? true : false;

	NV_ENC_INITIALIZE_PARAMS initializeParams = pEnc->GetinitializeParams();
	bool bWriteIVFFileHeader = true;

	std::unique_ptr<NvCUStream> pCUStream;
	if (bUseCUStream)
	{
		// Allocate CUDA streams
		pCUStream.reset(new NvCUStream(reinterpret_cast<CUcontext>(pEnc->GetDevice()), cuStreamType, pEnc));
	}

	std::unique_ptr<uint8_t[]> pHostFrame(new uint8_t[nFrameSize]);
	int nFrame = 0;

	// Encoding loop
	while (true)
	{
        // Read real data from input
		std::streamsize nRead = fpIn.read(reinterpret_cast<char*>(pHostFrame.get()), nFrameSize).gcount();
		// For receiving encoded packets
		std::vector<NV_ENC_OUTPUT_PTR> pVideoMemBfr;

		if (nRead == nFrameSize)
		{
			const NvEncInputFrame* encoderInputFrame = pEnc->GetNextInputFrame();
			NvEncoderCuda::CopyToDeviceFrame(cuContext, pHostFrame.get(), 0, (CUdeviceptr)encoderInputFrame->inputPtr,
				(int)encoderInputFrame->pitch,
				pEnc->GetEncodeWidth(),
				pEnc->GetEncodeHeight(),
				CU_MEMORYTYPE_HOST,
				encoderInputFrame->bufferFormat,
				encoderInputFrame->chromaOffsets,
				encoderInputFrame->numChromaPlanes,
				false,
				bUseCUStream ? pCUStream->GetInputCUStream() : NULL);

			pEnc->EncodeFrame(pVideoMemBfr);
            nFrame++;
		}
		if (nRead != nFrameSize) break;
    }
	std::cout << "Total frames in test file " << nFrame << std::endl;

    int nFrameTarget = 2500;
    auto start = std::chrono::high_resolution_clock::now();
    std::vector<NV_ENC_OUTPUT_PTR> pVideoMemBfr;
    for (int i = 0; i < nFrameTarget; i++) {
        pEnc->EncodeFrame(pVideoMemBfr);
        pVideoMemBfr.clear();
    }
    auto stop = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(stop - start);

    double throughput = (nFrameTarget * (nFrameSize / 1024.0 / 1024.0 / 1024.0)) / (duration.count() / 1.0e6);
    double fps = nFrameTarget / (duration.count() / 1.0e6);
    std::cout << std::setprecision(2) << std::fixed;

	std::cout << "Total size: " << (nFrameTarget * (nFrameSize / 1024.0 / 1024.0 / 1024.0))  << " GB" << std::endl;
    std::cout << "Throughput: " << throughput << " GB/s (" << throughput * 8 << " Gbps)" << std::endl;
    std::cout << "FPS: " << fps << std::endl;

	pEnc->DestroyEncoder();
}

void ThreadEncode(
	NvEncoderOutputInVidMemCuda *pEnc,
	int nFrameTarget
) {
    std::vector<NV_ENC_OUTPUT_PTR> pVideoMemBfr;
    for (int i = 0; i < nFrameTarget; i++) {
        pEnc->EncodeFrame(pVideoMemBfr);
        pVideoMemBfr.clear();
    }
	pEnc->EndEncode(pVideoMemBfr);
}

void EncodeCudaOpInVidMemMultiThreads(int nThreads, int nWidth, int nHeight, NV_ENC_BUFFER_FORMAT eFormat, NvEncoderInitParam encodeCLIOptions, std::ifstream &fpIn, int32_t cuStreamType, CUdevice cuDevice)
{
    using NvEncPtr = std::unique_ptr<NvEncoderOutputInVidMemCuda>;
	using NvCUStreamPtr = std::unique_ptr<NvCUStream>;
	std::vector<NvEncPtr> vEnc;
	std::vector<NvCUStreamPtr> vCUStream;

	bool bUseCUStream = cuStreamType != -1 ? true : false;
	CUcontext cuContext = NULL;
	for (int i = 0; i < nThreads; i++) {
		ck(cuCtxCreate(&cuContext, CU_CTX_SCHED_BLOCKING_SYNC, cuDevice));

		NvEncPtr pEnc(new NvEncoderOutputInVidMemCuda(cuContext, nWidth, nHeight, eFormat));
		InitializeEncoder(pEnc, encodeCLIOptions, eFormat);

		NvCUStreamPtr pCUStream;
		if (bUseCUStream)
		{
			pCUStream.reset(new NvCUStream(reinterpret_cast<CUcontext>(pEnc->GetDevice()), cuStreamType, pEnc));
		}
		vEnc.push_back(std::move(pEnc));
		vCUStream.push_back(std::move(pCUStream));
	}

	int nFrameSize = vEnc[0]->GetFrameSize();
	std::unique_ptr<uint8_t[]> pHostFrame(new uint8_t[nFrameSize]);
	int nFrame = 0;

	// Encoding loop
	while (true)
	{
        // Read real data from input
		std::streamsize nRead = fpIn.read(reinterpret_cast<char*>(pHostFrame.get()), nFrameSize).gcount();
		// For receiving encoded packets
		std::vector<NV_ENC_OUTPUT_PTR> pVideoMemBfr;

		if (nRead == nFrameSize)
		{
			for (int i = 0; i < nThreads; i++) {
				NvEncPtr& pEnc = vEnc[i];
				NvCUStreamPtr& pCUStream = vCUStream[i];
				CUcontext cuContext = reinterpret_cast<CUcontext>(pEnc->GetDevice());
				const NvEncInputFrame* encoderInputFrame = pEnc->GetNextInputFrame();
				NvEncoderCuda::CopyToDeviceFrame(cuContext, pHostFrame.get(), 0, (CUdeviceptr)encoderInputFrame->inputPtr,
					(int)encoderInputFrame->pitch,
					pEnc->GetEncodeWidth(),
					pEnc->GetEncodeHeight(),
					CU_MEMORYTYPE_HOST,
					encoderInputFrame->bufferFormat,
					encoderInputFrame->chromaOffsets,
					encoderInputFrame->numChromaPlanes,
					false,
					bUseCUStream ? pCUStream->GetInputCUStream() : NULL);

				pEnc->EncodeFrame(pVideoMemBfr);
			}
            nFrame++;
		}
		if (nRead != nFrameSize) break;
    }
	std::cout << "Total frames in test file " << nFrame << std::endl;

    int nFrameTarget = 2500;
	std::vector<NvThread> vThread;

    auto start = std::chrono::high_resolution_clock::now();

	for (int i = 0; i < nThreads; i++) 
	{
		vThread.push_back(NvThread(std::thread(ThreadEncode,
			vEnc[i].get(), 
			nFrameTarget
		)));
	}
	for (auto& t : vThread)
		t.join();

    auto stop = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(stop - start);

    double throughput = (nFrameTarget * nThreads * (nFrameSize / 1024.0 / 1024.0 / 1024.0)) / (duration.count() / 1.0e6);
    double fps = nFrameTarget * nThreads / (duration.count() / 1.0e6);
    std::cout << std::setprecision(2) << std::fixed;

	std::cout << "Num of encoding threads: " << nThreads << std::endl;
	std::cout << "Total size: " << (nFrameTarget * (nFrameSize / 1024.0 / 1024.0 / 1024.0))  << " GB" << std::endl;
    std::cout << "Throughput: " << throughput << " GB/s (" << throughput * 8 << " Gbps)" << std::endl;
    std::cout << "FPS: " << fps << std::endl;

	for (auto& pEnc : vEnc) {
		pEnc->DestroyEncoder();
	}
}


int main(int argc, char **argv)
{
	char szInFilePath[256] = "",
		szOutFilePath[256] = "";
	int nWidth = 0, nHeight = 0;
	NV_ENC_BUFFER_FORMAT eFormat = NV_ENC_BUFFER_FORMAT_IYUV;
	int iGpu = 0;
	int nThreads = 0;
	try
	{
		NvEncoderInitParam encodeCLIOptions;
		int cuStreamType = -1;
		ParseCommandLine(argc, argv, szInFilePath, nWidth, nHeight, eFormat, encodeCLIOptions, iGpu,
			cuStreamType, nThreads);

		CheckInputFile(szInFilePath);
		ValidateResolution(nWidth, nHeight);

		ck(cuInit(0));
		int nGpu = 0;
		ck(cuDeviceGetCount(&nGpu));
		if (iGpu < 0 || iGpu >= nGpu)
		{
			std::cout << "GPU ordinal out of range. Should be within [" << 0 << ", " << nGpu - 1 << "]" << std::endl;
			return 1;
		}
		CUdevice cuDevice = 0;
		ck(cuDeviceGet(&cuDevice, iGpu));
		char szDeviceName[80];
		ck(cuDeviceGetName(szDeviceName, sizeof(szDeviceName), cuDevice));
		std::cout << "GPU in use: " << szDeviceName << std::endl;

		// Open input file
		std::ifstream fpIn(szInFilePath, std::ifstream::in | std::ifstream::binary);
		if (!fpIn)
		{
			std::ostringstream err;
			err << "Unable to open input file: " << szInFilePath << std::endl;
			throw std::invalid_argument(err.str());
		}

		// Encode
		if (nThreads > 0) {
			EncodeCudaOpInVidMemMultiThreads(nThreads, nWidth, nHeight, eFormat, encodeCLIOptions, fpIn, cuStreamType, cuDevice);
		}
		else {
			CUcontext cuContext = NULL;
			ck(cuCtxCreate(&cuContext, CU_CTX_SCHED_BLOCKING_SYNC, cuDevice));
			EncodeCudaOpInVidMem(nWidth, nHeight, eFormat, encodeCLIOptions, cuContext, fpIn, cuStreamType);
		}

		fpIn.close();
	}
	catch (const std::exception &ex)
	{
		std::cout << ex.what();
		return 1;
	}
	return 0;
}
