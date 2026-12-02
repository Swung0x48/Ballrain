// Native Win11 Per-PID Process Loopback audio recorder (48 kHz, 16-bit stereo PCM WAV + QPC sync JSON).
// Uses ActivateAudioInterfaceAsync(VIRTUAL_AUDIO_DEVICE_PROCESS_LOOPBACK, ...) with
// PROCESS_LOOPBACK_MODE_INCLUDE_TARGET_PROCESS_TREE so ONLY the target process tree is captured
// (zero desktop / browser / OS audio bleed).
//
// Optional helper mode:
//   --route-pid <pid> --endpoint-match "Virtual Audio Cable"
//   Routes the target PID's render output to the matching active WASAPI render endpoint (e.g. VAC Line 1)
//   using Windows 10/11 IAudioPolicyConfigFactory::SetPersistedDefaultAudioEndpoint so user speakers stay silent.
//
// Capture usage:
//   proc_audio_cap.exe --pid <pid> --out <wav> [--meta <json>] [--max-s <sec>] [--stop-event <name>]
//                      [--route-match <substr>]

#ifndef _CRT_SECURE_NO_WARNINGS
#define _CRT_SECURE_NO_WARNINGS
#endif
#ifndef NTDDI_VERSION
#define NTDDI_VERSION NTDDI_WIN10_FE
#endif
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif

#include <Windows.h>
#include <initguid.h>
#include <objbase.h>
#include <mmdeviceapi.h>
#include <propsys.h>
#include <functiondiscoverykeys_devpkey.h>
#include <audioclient.h>
#include <audioclientactivationparams.h>
#include <propvarutil.h>
#include <roapi.h>
#include <winstring.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#pragma comment(lib, "mmdevapi.lib")
#pragma comment(lib, "ole32.lib")
#pragma comment(lib, "runtimeobject.lib")

namespace {

// Undocumented Win10/11 AudioPolicyConfig WinRT interface (identical to Windows Sound Mixer per-app routing).
// 21H2 / Win11 IID: {ab3d4648-e242-459f-b02f-541c70306324}
static const GUID IID_IAudioPolicyConfigFactory21H2 = {
    0xab3d4648, 0xe242, 0x459f, {0xb0, 0x2f, 0x54, 0x1c, 0x70, 0x30, 0x63, 0x24}};
// Win10 1803-21H1 fallback IID: {2a59116d-6c4f-45e0-a74f-707e3fef9258}
static const GUID IID_IAudioPolicyConfigFactoryLegacy = {
    0x2a59116d, 0x6c4f, 0x45e0, {0xa7, 0x4f, 0x70, 0x7e, 0x3f, 0xef, 0x92, 0x58}};

struct IAudioPolicyConfigFactory21H2 : public IInspectable {
    virtual HRESULT STDMETHODCALLTYPE _r0() = 0;
    virtual HRESULT STDMETHODCALLTYPE _r1() = 0;
    virtual HRESULT STDMETHODCALLTYPE _r2() = 0;
    virtual HRESULT STDMETHODCALLTYPE _r3() = 0;
    virtual HRESULT STDMETHODCALLTYPE _r4() = 0;
    virtual HRESULT STDMETHODCALLTYPE _r5() = 0;
    virtual HRESULT STDMETHODCALLTYPE _r6() = 0;
    virtual HRESULT STDMETHODCALLTYPE _r7() = 0;
    virtual HRESULT STDMETHODCALLTYPE _r8() = 0;
    virtual HRESULT STDMETHODCALLTYPE _r9() = 0;
    virtual HRESULT STDMETHODCALLTYPE _r10() = 0;
    virtual HRESULT STDMETHODCALLTYPE _r11() = 0;
    virtual HRESULT STDMETHODCALLTYPE _r12() = 0;
    virtual HRESULT STDMETHODCALLTYPE _r13() = 0;
    virtual HRESULT STDMETHODCALLTYPE _r14() = 0;
    virtual HRESULT STDMETHODCALLTYPE _r15() = 0;
    virtual HRESULT STDMETHODCALLTYPE _r16() = 0;
    virtual HRESULT STDMETHODCALLTYPE _r17() = 0;
    virtual HRESULT STDMETHODCALLTYPE _r18() = 0;
    virtual HRESULT STDMETHODCALLTYPE SetPersistedDefaultAudioEndpoint(
        DWORD processId, EDataFlow flow, ERole role, HSTRING deviceId) = 0;
    virtual HRESULT STDMETHODCALLTYPE GetPersistedDefaultAudioEndpoint(
        DWORD processId, EDataFlow flow, ERole role, HSTRING *deviceId) = 0;
    virtual HRESULT STDMETHODCALLTYPE ClearAllPersistedApplicationDefaultEndpoints() = 0;
};

// Device interface GUID for audio render endpoints (DEVINTERFACE_AUDIO_RENDER)
static const wchar_t kDevInterfaceRender[] = L"{e6327cad-dcec-4949-ae8a-991e976a79d2}";

static std::wstring ToLowerW(const std::wstring &s) {
    std::wstring out = s;
    for (wchar_t &c : out) {
        if (c >= L'A' && c <= L'Z')
            c = (wchar_t)(c - L'A' + L'a');
    }
    return out;
}

static bool FindRenderEndpointBySubstr(const std::wstring &matchSubstr, std::wstring &outId, std::wstring &outName) {
    IMMDeviceEnumerator *enumerator = nullptr;
    HRESULT hr = CoCreateInstance(__uuidof(MMDeviceEnumerator), nullptr, CLSCTX_ALL,
                                  __uuidof(IMMDeviceEnumerator), (void **)&enumerator);
    if (FAILED(hr) || !enumerator)
        return false;
    IMMDeviceCollection *coll = nullptr;
    hr = enumerator->EnumAudioEndpoints(eRender, DEVICE_STATE_ACTIVE, &coll);
    bool found = false;
    if (SUCCEEDED(hr) && coll) {
        UINT count = 0;
        coll->GetCount(&count);
        const std::wstring needle = ToLowerW(matchSubstr);
        for (UINT i = 0; i < count && !found; ++i) {
            IMMDevice *dev = nullptr;
            if (FAILED(coll->Item(i, &dev)) || !dev)
                continue;
            IPropertyStore *props = nullptr;
            if (SUCCEEDED(dev->OpenPropertyStore(STGM_READ, &props)) && props) {
                PROPVARIANT pv;
                PropVariantInit(&pv);
                if (SUCCEEDED(props->GetValue(PKEY_Device_FriendlyName, &pv)) && pv.vt == VT_LPWSTR && pv.pwszVal) {
                    std::wstring fname(pv.pwszVal);
                    if (ToLowerW(fname).find(needle) != std::wstring::npos) {
                        LPWSTR devId = nullptr;
                        if (SUCCEEDED(dev->GetId(&devId)) && devId) {
                            outId = devId;
                            outName = fname;
                            CoTaskMemFree(devId);
                            found = true;
                        }
                    }
                }
                PropVariantClear(&pv);
                props->Release();
            }
            dev->Release();
        }
        coll->Release();
    }
    enumerator->Release();
    return found;
}

static bool RouteProcessToEndpoint(DWORD pid, const std::wstring &endpointId, std::string &errOut) {
    // Win11 AudioPolicyConfig expects the MMDEVAPI device interface path:
    //   \\?\SWD#MMDEVAPI#<endpointId>#{e6327cad-dcec-4949-ae8a-991e976a79d2}
    // Check first whether the system default render endpoint already IS this endpoint (already silent-routed!).
    {
        IMMDeviceEnumerator *en = nullptr;
        if (SUCCEEDED(CoCreateInstance(__uuidof(MMDeviceEnumerator), nullptr, CLSCTX_ALL,
                                       __uuidof(IMMDeviceEnumerator), (void **)&en)) && en) {
            IMMDevice *defDev = nullptr;
            if (SUCCEEDED(en->GetDefaultAudioEndpoint(eRender, eConsole, &defDev)) && defDev) {
                LPWSTR defId = nullptr;
                bool same = false;
                if (SUCCEEDED(defDev->GetId(&defId)) && defId) {
                    same = (_wcsicmp(defId, endpointId.c_str()) == 0);
                    CoTaskMemFree(defId);
                }
                defDev->Release();
                if (same) {
                    en->Release();
                    return true;
                }
            }
            en->Release();
        }
    }
    const std::wstring ifacePath = L"\\\\?\\SWD#MMDEVAPI#" + endpointId + L"#" + kDevInterfaceRender;
    HSTRING hClass = nullptr;
    const wchar_t kClassName[] = L"Windows.Media.Internal.AudioPolicyConfig";
    HRESULT hr = WindowsCreateString(kClassName, (UINT32)wcslen(kClassName), &hClass);
    if (FAILED(hr)) {
        errOut = "WindowsCreateString(class) failed";
        return false;
    }
    IAudioPolicyConfigFactory21H2 *factory = nullptr;
    hr = RoGetActivationFactory(hClass, IID_IAudioPolicyConfigFactory21H2, (void **)&factory);
    if (FAILED(hr) || !factory) {
        hr = RoGetActivationFactory(hClass, IID_IAudioPolicyConfigFactoryLegacy, (void **)&factory);
    }
    bool ok = false;
    if (SUCCEEDED(hr) && factory) {
        for (const std::wstring &cand : {ifacePath, endpointId}) {
            HSTRING hDev = nullptr;
            if (FAILED(WindowsCreateString(cand.c_str(), (UINT32)cand.size(), &hDev)))
                continue;
            HRESULT hr1 = factory->SetPersistedDefaultAudioEndpoint(pid, eRender, eConsole, hDev);
            HRESULT hr2 = factory->SetPersistedDefaultAudioEndpoint(pid, eRender, eMultimedia, hDev);
            WindowsDeleteString(hDev);
            if (SUCCEEDED(hr1) && SUCCEEDED(hr2)) {
                ok = true;
                break;
            }
            char buf[128];
            std::snprintf(buf, sizeof(buf), "SetPersistedDefaultAudioEndpoint failed (0x%08lX, 0x%08lX)",
                          (unsigned long)hr1, (unsigned long)hr2);
            errOut = buf;
        }
        factory->Release();
    } else {
        char buf[128];
        std::snprintf(buf, sizeof(buf), "RoGetActivationFactory failed (0x%08lX)", (unsigned long)hr);
        errOut = buf;
    }
    WindowsDeleteString(hClass);
    return ok;
}

class ActivationHandler final : public IActivateAudioInterfaceCompletionHandler, public IAgileObject {
public:
    ActivationHandler() : m_ref(1), m_done(CreateEventW(nullptr, TRUE, FALSE, nullptr)) {}
    ~ActivationHandler() {
        if (m_client)
            m_client->Release();
        if (m_done)
            CloseHandle(m_done);
    }

    ULONG STDMETHODCALLTYPE AddRef() override { return (ULONG)InterlockedIncrement(&m_ref); }
    ULONG STDMETHODCALLTYPE Release() override {
        ULONG r = (ULONG)InterlockedDecrement(&m_ref);
        if (r == 0)
            delete this;
        return r;
    }
    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID riid, void **ppv) override {
        if (!ppv)
            return E_POINTER;
        if (riid == __uuidof(IUnknown) || riid == __uuidof(IActivateAudioInterfaceCompletionHandler)) {
            *ppv = static_cast<IActivateAudioInterfaceCompletionHandler *>(this);
            AddRef();
            return S_OK;
        }
        if (riid == __uuidof(IAgileObject)) {
            *ppv = static_cast<IAgileObject *>(this);
            AddRef();
            return S_OK;
        }
        *ppv = nullptr;
        return E_NOINTERFACE;
    }

    HRESULT STDMETHODCALLTYPE ActivateCompleted(IActivateAudioInterfaceAsyncOperation *op) override {
        HRESULT hrActivate = E_FAIL;
        IUnknown *unk = nullptr;
        HRESULT hr = op->GetActivateResult(&hrActivate, &unk);
        if (SUCCEEDED(hr) && SUCCEEDED(hrActivate) && unk) {
            hr = unk->QueryInterface(__uuidof(IAudioClient), (void **)&m_client);
            unk->Release();
            m_hr = hr;
        } else {
            m_hr = FAILED(hr) ? hr : hrActivate;
        }
        SetEvent(m_done);
        return S_OK;
    }

    HANDLE Event() const { return m_done; }
    HRESULT Result() const { return m_hr; }
    IAudioClient *DetachClient() {
        IAudioClient *c = m_client;
        m_client = nullptr;
        return c;
    }

private:
    volatile LONG m_ref;
    HANDLE m_done;
    HRESULT m_hr = E_FAIL;
    IAudioClient *m_client = nullptr;
};

#pragma pack(push, 1)
struct WavHeader {
    char riff[4];
    uint32_t chunkSize;
    char wave[4];
    char fmt[4];
    uint32_t subchunk1Size;
    uint16_t audioFormat;
    uint16_t numChannels;
    uint32_t sampleRate;
    uint32_t byteRate;
    uint16_t blockAlign;
    uint16_t bitsPerSample;
    char data[4];
    uint32_t dataSize;
};
#pragma pack(pop)
static_assert(sizeof(WavHeader) == 44, "WAV header must be 44 bytes");

static std::atomic<bool> g_ctrlStop{false};

static BOOL WINAPI CtrlHandler(DWORD) {
    g_ctrlStop.store(true);
    return TRUE;
}

static std::string WideToUtf8(const std::wstring &w) {
    if (w.empty())
        return {};
    int n = WideCharToMultiByte(CP_UTF8, 0, w.c_str(), (int)w.size(), nullptr, 0, nullptr, nullptr);
    std::string out(n, '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.c_str(), (int)w.size(), out.data(), n, nullptr, nullptr);
    return out;
}

static std::string JsonEscape(const std::string &s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        if (c == '\\')
            out += "\\\\";
        else if (c == '"')
            out += "\\\"";
        else if (c >= 0x20)
            out += (char)c;
    }
    return out;
}

static bool WriteAll(HANDLE h, const void *buf, size_t n) {
    const BYTE *p = static_cast<const BYTE *>(buf);
    while (n > 0) {
        DWORD chunk = (DWORD)std::min<size_t>(n, 1u << 20);
        DWORD written = 0;
        if (!WriteFile(h, p, chunk, &written, nullptr) || written == 0)
            return false;
        p += written;
        n -= written;
    }
    return true;
}

}  // namespace

int wmain(int argc, wchar_t **argv) {
    DWORD targetPid = 0;
    std::wstring outWav;
    std::wstring outMeta;
    std::wstring stopEventName;
    std::wstring routeMatch;
    double maxSec = 600.0;
    bool routeOnly = false;

    for (int i = 1; i < argc; ++i) {
        std::wstring a = argv[i];
        auto next = [&]() -> std::wstring {
            return (i + 1 < argc) ? std::wstring(argv[++i]) : std::wstring();
        };
        if (a == L"--pid")
            targetPid = (DWORD)wcstoul(next().c_str(), nullptr, 10);
        else if (a == L"--out")
            outWav = next();
        else if (a == L"--meta")
            outMeta = next();
        else if (a == L"--stop-event")
            stopEventName = next();
        else if (a == L"--max-s")
            maxSec = wcstod(next().c_str(), nullptr);
        else if (a == L"--route-match")
            routeMatch = next();
        else if (a == L"--route-only")
            routeOnly = true;
    }

    if (targetPid == 0 || (!routeOnly && outWav.empty())) {
        std::fwprintf(stderr, L"usage: proc_audio_cap --pid <pid> --out <wav> [--meta <json>] "
                              L"[--max-s <sec>] [--stop-event <name>] [--route-match <substr>] [--route-only]\n");
        return 2;
    }

    SetConsoleCtrlHandler(CtrlHandler, TRUE);

    HRESULT hrInit = RoInitialize(RO_INIT_MULTITHREADED);
    bool roOwned = SUCCEEDED(hrInit);
    if (FAILED(hrInit) && hrInit != RPC_E_CHANGED_MODE) {
        hrInit = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
        if (FAILED(hrInit) && hrInit != RPC_E_CHANGED_MODE) {
            std::fprintf(stderr, "COM/WinRT init failed: 0x%08lX\n", (unsigned long)hrInit);
            return 1;
        }
    }

    std::wstring routedName;
    std::string routeErr;
    bool routedOk = false;
    if (!routeMatch.empty()) {
        std::wstring epId;
        if (FindRenderEndpointBySubstr(routeMatch, epId, routedName)) {
            routedOk = RouteProcessToEndpoint(targetPid, epId, routeErr);
        } else {
            routeErr = "no active render endpoint matching substring";
        }
        if (routeOnly) {
            if (routedOk) {
                std::fprintf(stdout, "{\"ok\": true, \"pid\": %lu, \"endpoint\": \"%s\"}\n",
                             (unsigned long)targetPid, JsonEscape(WideToUtf8(routedName)).c_str());
            } else {
                std::fprintf(stderr, "route failed: %s\n", routeErr.c_str());
            }
            if (roOwned)
                RoUninitialize();
            return routedOk ? 0 : 1;
        }
    }

    HANDLE targetProc = OpenProcess(SYNCHRONIZE, FALSE, targetPid);
    HANDLE stopEv = nullptr;
    if (!stopEventName.empty())
        stopEv = CreateEventW(nullptr, TRUE, FALSE, stopEventName.c_str());

    // Activate Win11 Per-PID Process Loopback
    AUDIOCLIENT_ACTIVATION_PARAMS actParams = {};
    actParams.ActivationType = AUDIOCLIENT_ACTIVATION_TYPE_PROCESS_LOOPBACK;
    actParams.ProcessLoopbackParams.ProcessLoopbackMode = PROCESS_LOOPBACK_MODE_INCLUDE_TARGET_PROCESS_TREE;
    actParams.ProcessLoopbackParams.TargetProcessId = targetPid;

    PROPVARIANT pv = {};
    pv.vt = VT_BLOB;
    pv.blob.cbSize = sizeof(actParams);
    pv.blob.pBlobData = reinterpret_cast<BYTE *>(&actParams);

    auto *handler = new ActivationHandler();
    IActivateAudioInterfaceAsyncOperation *asyncOp = nullptr;
    HRESULT hr = ActivateAudioInterfaceAsync(VIRTUAL_AUDIO_DEVICE_PROCESS_LOOPBACK, __uuidof(IAudioClient),
                                             &pv, handler, &asyncOp);
    if (FAILED(hr)) {
        std::fprintf(stderr, "ActivateAudioInterfaceAsync failed: 0x%08lX\n", (unsigned long)hr);
        handler->Release();
        if (stopEv) CloseHandle(stopEv);
        if (targetProc) CloseHandle(targetProc);
        if (roOwned) RoUninitialize();
        return 1;
    }

    WaitForSingleObject(handler->Event(), 10000);
    if (asyncOp)
        asyncOp->Release();
    IAudioClient *client = handler->DetachClient();
    HRESULT actHr = handler->Result();
    handler->Release();
    if (FAILED(actHr) || !client) {
        std::fprintf(stderr, "Process loopback activation failed: 0x%08lX\n", (unsigned long)actHr);
        if (stopEv) CloseHandle(stopEv);
        if (targetProc) CloseHandle(targetProc);
        if (roOwned) RoUninitialize();
        return 1;
    }

    // 48 kHz, 16-bit signed PCM stereo
    WAVEFORMATEX wfx = {};
    wfx.wFormatTag = WAVE_FORMAT_PCM;
    wfx.nChannels = 2;
    wfx.nSamplesPerSec = 48000;
    wfx.wBitsPerSample = 16;
    wfx.nBlockAlign = (WORD)(wfx.nChannels * (wfx.wBitsPerSample / 8));
    wfx.nAvgBytesPerSec = wfx.nSamplesPerSec * wfx.nBlockAlign;

    const DWORD flagsBase = AUDCLNT_STREAMFLAGS_LOOPBACK | AUDCLNT_STREAMFLAGS_EVENTCALLBACK;
    hr = client->Initialize(AUDCLNT_SHAREMODE_SHARED, flagsBase, 0, 0, &wfx, nullptr);
    if (FAILED(hr)) {
        hr = client->Initialize(
            AUDCLNT_SHAREMODE_SHARED,
            flagsBase | AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM | AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY,
            0, 0, &wfx, nullptr);
    }
    if (FAILED(hr)) {
        std::fprintf(stderr, "IAudioClient::Initialize failed: 0x%08lX\n", (unsigned long)hr);
        client->Release();
        if (stopEv) CloseHandle(stopEv);
        if (targetProc) CloseHandle(targetProc);
        if (roOwned) RoUninitialize();
        return 1;
    }

    HANDLE sampleEv = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    hr = client->SetEventHandle(sampleEv);
    IAudioCaptureClient *capClient = nullptr;
    if (SUCCEEDED(hr))
        hr = client->GetService(__uuidof(IAudioCaptureClient), (void **)&capClient);
    if (FAILED(hr) || !capClient) {
        std::fprintf(stderr, "GetService(IAudioCaptureClient) failed: 0x%08lX\n", (unsigned long)hr);
        if (sampleEv) CloseHandle(sampleEv);
        client->Release();
        if (stopEv) CloseHandle(stopEv);
        if (targetProc) CloseHandle(targetProc);
        if (roOwned) RoUninitialize();
        return 1;
    }

    HANDLE wavFile = CreateFileW(outWav.c_str(), GENERIC_WRITE, FILE_SHARE_READ, nullptr, CREATE_ALWAYS,
                                 FILE_ATTRIBUTE_NORMAL, nullptr);
    if (wavFile == INVALID_HANDLE_VALUE) {
        std::fprintf(stderr, "CreateFile(%ls) failed: %lu\n", outWav.c_str(), GetLastError());
        capClient->Release();
        CloseHandle(sampleEv);
        client->Release();
        if (stopEv) CloseHandle(stopEv);
        if (targetProc) CloseHandle(targetProc);
        if (roOwned) RoUninitialize();
        return 1;
    }

    WavHeader hdr = {};
    std::memcpy(hdr.riff, "RIFF", 4);
    std::memcpy(hdr.wave, "WAVE", 4);
    std::memcpy(hdr.fmt, "fmt ", 4);
    hdr.subchunk1Size = 16;
    hdr.audioFormat = 1;  // PCM
    hdr.numChannels = wfx.nChannels;
    hdr.sampleRate = wfx.nSamplesPerSec;
    hdr.byteRate = wfx.nAvgBytesPerSec;
    hdr.blockAlign = wfx.nBlockAlign;
    hdr.bitsPerSample = wfx.wBitsPerSample;
    std::memcpy(hdr.data, "data", 4);
    WriteAll(wavFile, &hdr, sizeof(hdr));

    LARGE_INTEGER qpcFreqLi = {}, qpcStartLi = {}, qpcEndLi = {};
    QueryPerformanceFrequency(&qpcFreqLi);
    const int64_t qpcFreq = qpcFreqLi.QuadPart;

    hr = client->Start();
    if (FAILED(hr)) {
        std::fprintf(stderr, "IAudioClient::Start failed: 0x%08lX\n", (unsigned long)hr);
        CloseHandle(wavFile);
        capClient->Release();
        CloseHandle(sampleEv);
        client->Release();
        if (stopEv) CloseHandle(stopEv);
        if (targetProc) CloseHandle(targetProc);
        if (roOwned) RoUninitialize();
        return 1;
    }
    QueryPerformanceCounter(&qpcStartLi);
    const int64_t qpcStart = qpcStartLi.QuadPart;
    int64_t qpcFirstSample = 0;
    uint64_t wasapiQpc0 = 0;
    uint64_t totalFrames = 0;
    uint64_t silentFrames = 0;
    uint64_t discontCount = 0;
    double peak = 0.0;
    double sumSq = 0.0;
    std::vector<int16_t> zeros;

    auto drain = [&]() {
        UINT32 pktLen = 0;
        while (SUCCEEDED(capClient->GetNextPacketSize(&pktLen)) && pktLen > 0) {
            BYTE *data = nullptr;
            UINT32 nFrames = 0;
            DWORD flags = 0;
            UINT64 devPos = 0, qpcPos = 0;
            HRESULT ghr = capClient->GetBuffer(&data, &nFrames, &flags, &devPos, &qpcPos);
            if (FAILED(ghr))
                break;
            if (nFrames > 0) {
                if (qpcFirstSample == 0) {
                    LARGE_INTEGER nowLi = {};
                    QueryPerformanceCounter(&nowLi);
                    // Estimate exact QPC of sample 0 of the first captured packet
                    const int64_t pktTicks = (int64_t)std::llround((double)nFrames * (double)qpcFreq / (double)wfx.nSamplesPerSec);
                    qpcFirstSample = nowLi.QuadPart - pktTicks;
                    wasapiQpc0 = qpcPos;
                }
                if (flags & AUDCLNT_BUFFERFLAGS_DATA_DISCONTINUITY)
                    ++discontCount;
                const size_t nSamples = (size_t)nFrames * wfx.nChannels;
                if ((flags & AUDCLNT_BUFFERFLAGS_SILENT) || !data) {
                    silentFrames += nFrames;
                    if (zeros.size() < nSamples)
                        zeros.assign(nSamples, 0);
                    WriteAll(wavFile, zeros.data(), nSamples * sizeof(int16_t));
                } else {
                    const int16_t *pcm = reinterpret_cast<const int16_t *>(data);
                    for (size_t k = 0; k < nSamples; ++k) {
                        const double v = (double)pcm[k] / 32768.0;
                        const double av = std::fabs(v);
                        if (av > peak)
                            peak = av;
                        sumSq += v * v;
                    }
                    WriteAll(wavFile, data, nSamples * sizeof(int16_t));
                }
                totalFrames += nFrames;
            }
            capClient->ReleaseBuffer(nFrames);
        }
    };

    HANDLE waitHandles[3] = {sampleEv, nullptr, nullptr};
    DWORD nWait = 1;
    DWORD idxProc = 99, idxStop = 99;
    if (targetProc) {
        idxProc = nWait;
        waitHandles[nWait++] = targetProc;
    }
    if (stopEv) {
        idxStop = nWait;
        waitHandles[nWait++] = stopEv;
    }

    const int64_t maxTicks = (int64_t)(maxSec * (double)qpcFreq);
    bool running = true;
    while (running && !g_ctrlStop.load()) {
        DWORD wr = WaitForMultipleObjects(nWait, waitHandles, FALSE, 25);
        drain();
        if (wr == WAIT_OBJECT_0 + idxProc || wr == WAIT_OBJECT_0 + idxStop)
            running = false;
        LARGE_INTEGER nowLi = {};
        QueryPerformanceCounter(&nowLi);
        if (nowLi.QuadPart - qpcStart >= maxTicks)
            running = false;
    }

    client->Stop();
    drain();
    QueryPerformanceCounter(&qpcEndLi);
    const int64_t qpcEnd = qpcEndLi.QuadPart;

    // Patch final WAV header sizes
    const uint64_t dataBytes64 = totalFrames * wfx.nBlockAlign;
    const uint32_t dataBytes = dataBytes64 > 0xFFFFFF00ull ? 0xFFFFFF00u : (uint32_t)dataBytes64;
    hdr.dataSize = dataBytes;
    hdr.chunkSize = 36u + dataBytes;
    SetFilePointer(wavFile, 0, nullptr, FILE_BEGIN);
    WriteAll(wavFile, &hdr, sizeof(hdr));
    FlushFileBuffers(wavFile);
    CloseHandle(wavFile);

    capClient->Release();
    CloseHandle(sampleEv);
    client->Release();
    if (stopEv) CloseHandle(stopEv);
    if (targetProc) CloseHandle(targetProc);

    const double rms = totalFrames > 0 ? std::sqrt(sumSq / ((double)totalFrames * wfx.nChannels)) : 0.0;
    const double durS = (double)totalFrames / (double)wfx.nSamplesPerSec;

    if (!outMeta.empty()) {
        std::wstring tmpMeta = outMeta + L".tmp";
        FILE *fp = _wfopen(tmpMeta.c_str(), L"wb");
        if (fp) {
            std::fprintf(
                fp,
                "{\n"
                "  \"pid\": %lu,\n"
                "  \"sample_rate\": %lu,\n"
                "  \"channels\": %u,\n"
                "  \"bits\": %u,\n"
                "  \"qpc_freq\": %lld,\n"
                "  \"qpc_start\": %lld,\n"
                "  \"qpc_first_sample\": %lld,\n"
                "  \"qpc_end\": %lld,\n"
                "  \"wasapi_qpc0_100ns\": %llu,\n"
                "  \"frames\": %llu,\n"
                "  \"silent_frames\": %llu,\n"
                "  \"duration_s\": %.6f,\n"
                "  \"peak\": %.6f,\n"
                "  \"rms\": %.6f,\n"
                "  \"discontinuity_count\": %llu,\n"
                "  \"routed_ok\": %s,\n"
                "  \"routed_endpoint\": \"%s\",\n"
                "  \"route_error\": \"%s\"\n"
                "}\n",
                (unsigned long)targetPid,
                (unsigned long)wfx.nSamplesPerSec,
                (unsigned)wfx.nChannels,
                (unsigned)wfx.wBitsPerSample,
                (long long)qpcFreq,
                (long long)qpcStart,
                (long long)(qpcFirstSample ? qpcFirstSample : qpcStart),
                (long long)qpcEnd,
                (unsigned long long)wasapiQpc0,
                (unsigned long long)totalFrames,
                (unsigned long long)silentFrames,
                durS, peak, rms,
                (unsigned long long)discontCount,
                routedOk ? "true" : "false",
                JsonEscape(WideToUtf8(routedName)).c_str(),
                JsonEscape(routeErr).c_str());
            std::fclose(fp);
            MoveFileExW(tmpMeta.c_str(), outMeta.c_str(), MOVEFILE_REPLACE_EXISTING);
        }
    }

    if (roOwned)
        RoUninitialize();
    return 0;
}
