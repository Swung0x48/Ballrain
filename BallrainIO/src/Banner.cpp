// Hand-over banner (the play tool, tools/play/client): a flashing full-width countdown drawn over the game while the
// last frames before the hand-over run at normal speed, then "开始！" for half a second; before that, during the
// fast replay, a progress bar with the time left.
//   BALLRAIN_BANNER_FRAME = K   the hand-over frame (m_FrameIndex == K when the player takes over); unset: no banner
//   BALLRAIN_BANNER_LEAD  = L   show it from frame K - L on (default 792 = 3 s at 264 fps)
// Drawing only (ImGui's foreground draw list inside BML+'s frame, OnProcess): nothing here touches the simulation.
#include "BallrainIO.h"

#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include <Windows.h>

#include "imgui.h"

void BallrainIO::BannerInit() {
    const char *k = std::getenv("BALLRAIN_BANNER_FRAME");
    m_BannerFrame = (k && *k) ? std::atoll(k) : -1;
    const char *l = std::getenv("BALLRAIN_BANNER_LEAD");
    m_BannerLead = (l && *l) ? std::atoll(l) : 792;
    const char *h = std::getenv("BALLRAIN_BANNER_HOLD");   // 1: the client holds the hand-over frame until Enter
    m_BannerHold = h && *h == '1';
    const char *lk = std::getenv("BALLRAIN_LIVE_KEYS");   // 1: the player's keys come from the game itself after K
    m_LiveKeys = lk && *lk == '1';
}

void BallrainIO::BannerDraw() {
    if (m_BannerFrame < 0 || ImGui::GetCurrentContext() == nullptr)
        return;
    const long long f = (long long) m_FrameIndex, k = m_BannerFrame;
    if (f > 0 && f < k - m_BannerLead) {
        BannerProgress(f, k);
        return;
    }
    if (f < k - m_BannerLead || f > k + 132)
        return;
    char text[96];
    if (f >= k - 2 && f <= k && m_BannerHold) {
        std::snprintf(text, sizeof(text), "按 回车 开始");   // the frame the game stays on until the player submits
    } else if (f < k) {
        const long long secs = (k - f + 263) / 264;   // whole seconds left, rounded up
        std::snprintf(text, sizeof(text), "准备接手  %lld", secs);
    } else {
        std::snprintf(text, sizeof(text), "开始！");
    }
    ImDrawList *dl = ImGui::GetForegroundDrawList();
    const ImVec2 ds = ImGui::GetIO().DisplaySize;
    if (dl == nullptr || ds.x <= 0 || ds.y <= 0)
        return;
    const bool on = (int) (ImGui::GetTime() * 4.0) % 2 == 0;   // flashes 2 times a second
    const float size = ds.y * 0.13f;
    ImFont *font = ImGui::GetFont();
    const ImVec2 ts = font->CalcTextSizeA(size, FLT_MAX, 0.0f, text);
    const ImVec2 pos((ds.x - ts.x) * 0.5f, ds.y * 0.40f - ts.y * 0.5f);
    dl->AddRectFilled(ImVec2(0, pos.y - size * 0.25f), ImVec2(ds.x, pos.y + ts.y + size * 0.25f), IM_COL32(0, 0, 0, on ? 150 : 90));
    const ImU32 color = f < k ? IM_COL32(255, 207, 90, on ? 255 : 150) : IM_COL32(126, 214, 154, 255);
    dl->AddText(font, size, ImVec2(pos.x + 3, pos.y + 3), IM_COL32(0, 0, 0, 200), text);
    dl->AddText(font, size, pos, color, text);
}

// The fast replay before the countdown: a bar along the bottom with the share replayed and the time left until the
// hand-over (the replay rate measured here, plus the normal-speed lead).
void BallrainIO::BannerProgress(long long f, long long k) {
    ImDrawList *dl = ImGui::GetForegroundDrawList();
    const ImVec2 ds = ImGui::GetIO().DisplaySize;
    if (dl == nullptr || ds.x <= 0 || ds.y <= 0)
        return;
    const unsigned long long now = ::GetTickCount64();
    if (m_BannerT0 == 0) {
        m_BannerT0 = now;
        m_BannerF0 = f;
    }
    const long long fast = k - m_BannerLead;
    const double done = fast > 0 ? (double) f / (double) fast : 1.0;
    const double el = (double) (now - m_BannerT0) / 1000.0;
    const double rate = el > 0.5 && f > m_BannerF0 ? (double) (f - m_BannerF0) / el : 0.0;
    char text[96];
    if (rate > 0) {
        const double left = (double) (fast - f) / rate + (double) m_BannerLead / 264.0;
        std::snprintf(text, sizeof(text), "回放到交接点  %d%%   离接手还有约 %d 秒", (int) (done * 100.0), (int) (left + 0.5));
    } else {
        std::snprintf(text, sizeof(text), "回放到交接点  %d%%", (int) (done * 100.0));
    }
    const float size = ds.y * 0.045f;
    ImFont *font = ImGui::GetFont();
    const ImVec2 ts = font->CalcTextSizeA(size, FLT_MAX, 0.0f, text);
    const float barH = ds.y * 0.022f, margin = ds.x * 0.06f;
    const float y = ds.y * 0.86f;
    dl->AddRectFilled(ImVec2(0, y - ts.y - size * 0.6f), ImVec2(ds.x, y + barH + size * 0.5f), IM_COL32(0, 0, 0, 140));
    dl->AddText(font, size, ImVec2((ds.x - ts.x) * 0.5f + 2, y - ts.y - size * 0.25f + 2), IM_COL32(0, 0, 0, 200), text);
    dl->AddText(font, size, ImVec2((ds.x - ts.x) * 0.5f, y - ts.y - size * 0.25f), IM_COL32(255, 207, 90, 255), text);
    const ImVec2 a(margin, y), b(ds.x - margin, y + barH);
    dl->AddRectFilled(a, b, IM_COL32(20, 20, 30, 220), barH * 0.5f);
    dl->AddRectFilled(a, ImVec2(a.x + (b.x - a.x) * (float) (done < 1.0 ? done : 1.0), b.y), IM_COL32(255, 207, 90, 255), barH * 0.5f);
    dl->AddRect(a, b, IM_COL32(184, 137, 58, 255), barH * 0.5f, 0, 2.0f);
}
