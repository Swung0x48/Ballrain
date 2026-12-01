// Hand-over banner (the play tool, tools/play/client): a flashing full-width countdown drawn over the game while the
// last frames before the hand-over run at normal speed, then "开始！" for half a second.
//   BALLRAIN_BANNER_FRAME = K   the hand-over frame (m_FrameIndex == K when the player takes over); unset: no banner
//   BALLRAIN_BANNER_LEAD  = L   show it from frame K - L on (default 792 = 3 s at 264 fps)
// Drawing only (ImGui's foreground draw list inside BML+'s frame, OnProcess): nothing here touches the simulation.
#include "BallrainIO.h"

#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "imgui.h"

void BallrainIO::BannerInit() {
    const char *k = std::getenv("BALLRAIN_BANNER_FRAME");
    m_BannerFrame = (k && *k) ? std::atoll(k) : -1;
    const char *l = std::getenv("BALLRAIN_BANNER_LEAD");
    m_BannerLead = (l && *l) ? std::atoll(l) : 792;
}

void BallrainIO::BannerDraw() {
    if (m_BannerFrame < 0 || ImGui::GetCurrentContext() == nullptr)
        return;
    const long long f = (long long) m_FrameIndex, k = m_BannerFrame;
    if (f < k - m_BannerLead || f > k + 132)
        return;
    char text[64];
    if (f < k) {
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
