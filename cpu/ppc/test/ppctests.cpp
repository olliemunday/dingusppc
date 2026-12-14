/*
DingusPPC - The Experimental PowerPC Macintosh emulator
Copyright (C) 2018-26 The DingusPPC Development Team
          (See CREDITS.MD for more details)

(You may also contact divingkxt or powermax2286 on Discord)

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with this program.  If not, see <https://www.gnu.org/licenses/>.
*/

#include "../ppcdisasm.h"
#include "../ppcemu.h"
#include <cfenv>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

using namespace std;

int ntested; // number of tested instructions
int nfailed; // number of failed instructions

bool doing_risu = false;

void ppc_exception_handler_risu(Except_Type exception_type, uint32_t srr1_bits);

#if defined(PPC_TESTS)
void ppc_exception_handler(Except_Type exception_type, uint32_t srr1_bits) {
    if (doing_risu)
        ppc_exception_handler_risu(exception_type, srr1_bits);
    else
        power_on = false;
}
#endif

void xer_ov_test(string mnem, uint32_t opcode) {
    ppc_state.gpr[3]        = 2;
    ppc_state.gpr[4]        = 2;
    ppc_state.spr[SPR::XER] = 0xFFFFFFFF;
    ppc_main_opcode(ppc_opcode_grabber, opcode);
    if (ppc_state.spr[SPR::XER] & 0x40000000UL) {
        cout << "Invalid " << mnem << " emulation! XER[OV] should not be set." << endl;
        nfailed++;
    }
    ntested++;
}

void xer_update_test() {
    xer_ov_test("ADDCO", 0x7C632414);
    xer_ov_test("ADDCO.", 0x7C632415);
    xer_ov_test("ADDO", 0x7C632614);
    xer_ov_test("ADDO.", 0x7C632615);
    xer_ov_test("ADDEO", 0x7C632514);
    xer_ov_test("ADDEO.", 0x7C632515);
    xer_ov_test("ADDMEO", 0x7C6305D4);
    xer_ov_test("ADDMEO.", 0x7C6305D5);
    xer_ov_test("ADDZEO", 0x7C630594);
    xer_ov_test("ADDZEO.", 0x7C630595);
    xer_ov_test("DIVWO", 0x7C6327D6);
    xer_ov_test("DIVWO.", 0x7C6327D7);
    xer_ov_test("DIVWUO", 0x7C632796);
    xer_ov_test("DIVWUO.", 0x7C632797);
    xer_ov_test("MULLWO", 0x7C6325D6);
    xer_ov_test("MULLWO.", 0x7C6325D7);
    xer_ov_test("NEGO", 0x7C6304D0);
    xer_ov_test("NEGO.", 0x7C6304D1);
    xer_ov_test("SUBFO", 0x7C632450);
    xer_ov_test("SUBFO.", 0x7C632451);
    xer_ov_test("SUBFCO", 0x7C632410);
    xer_ov_test("SUBFCO.", 0x7C632411);
    xer_ov_test("SUBFEO", 0x7C632510);
    xer_ov_test("SUBFEO.", 0x7C632511);
    xer_ov_test("SUBFMEO", 0x7C6305D0);
    xer_ov_test("SUBFMEO.", 0x7C6305D1);
    xer_ov_test("SUBFZEO", 0x7C630590);
    xer_ov_test("SUBFZEO.", 0x7C630591);
}

/** testing vehicle */
static void read_test_data() {
    string line, token;
    int i, lineno;
    uint32_t opcode, dest, src1, src2, check_xer, check_cr;

    ifstream tfstream("ppcinttests.csv");
    if (!tfstream.is_open()) {
        cout << "Could not open tests CSV file. Exiting..." << endl;
        return;
    }

    lineno = 0;

    while (getline(tfstream, line)) {
        lineno++;

        if (line.empty() || !line.rfind("#", 0))
            continue; /* skip empty/comment lines */

        istringstream lnstream(line);

        vector<string> tokens;

        while (getline(lnstream, token, ',')) {
            tokens.push_back(token);
        }

        if (tokens.size() < 5) {
            cout << "Too few values in line " << lineno << ". Skipping..." << endl;
            continue;
        }

        opcode = (uint32_t)stoul(tokens[1], NULL, 16);

        dest      = 0;
        src1      = 0;
        src2      = 0;
        check_xer = 0;
        check_cr  = 0;

        for (i = 2; i < tokens.size(); i++) {
            if (tokens[i].rfind("rD=", 0) == 0) {
                dest = (uint32_t)stoul(tokens[i].substr(3), NULL, 16);
            } else if (tokens[i].rfind("rA=", 0) == 0) {
                src1 = (uint32_t)stoul(tokens[i].substr(3), NULL, 16);
            } else if (tokens[i].rfind("rB=", 0) == 0) {
                src2 = (uint32_t)stoul(tokens[i].substr(3), NULL, 16);
            } else if (tokens[i].rfind("XER=", 0) == 0) {
                check_xer = (uint32_t)stoul(tokens[i].substr(4), NULL, 16);
            } else if (tokens[i].rfind("CR=", 0) == 0) {
                check_cr = (uint32_t)stoul(tokens[i].substr(3), NULL, 16);
            } else {
                cout << "Unknown parameter " << tokens[i] << " in line " << lineno << ". Exiting..."
                     << endl;
                exit(0);
            }
        }

        ppc_state.gpr[3]        = src1;
        ppc_state.gpr[4]        = src2;

        ppc_state.spr[SPR::XER] = 0;
        ppc_state.cr            = 0;

        ppc_main_opcode(ppc_opcode_grabber, opcode);

        ntested++;

        if ((tokens[0].rfind("CMP") && (ppc_state.gpr[3] != dest)) ||
            (ppc_state.spr[SPR::XER] != check_xer) || (ppc_state.cr != check_cr)) {
            cout << "Mismatch: instr=" << tokens[0] << ", src1=0x" << hex << src1 << ", src2=0x"
                 << hex << src2 << endl;
            cout << "expected: dest=0x" << hex << dest << ", XER=0x" << hex << check_xer
                 << ", CR=0x" << hex << check_cr << endl;
            cout << "got: dest=0x" << hex << ppc_state.gpr[3] << ", XER=0x" << hex
                 << ppc_state.spr[SPR::XER] << ", CR=0x" << hex << ppc_state.cr << endl;
            cout << "Test file line #: " << dec << lineno << endl << endl;

            nfailed++;
        }
    }
}

double double_from_string(string str) {
    if (str ==     "snan")
        return std::numeric_limits<double>::signaling_NaN();
    if (str ==     "qnan")
        return std::numeric_limits<double>::quiet_NaN();
    if (str == "-FLT_MAX")
        return -std::numeric_limits<float>::max();
    if (str == "-FLT_MIN")
        return -std::numeric_limits<float>::min();
    if (str == "-DBL_MAX")
        return -std::numeric_limits<double>::max();
    if (str == "-DBL_MIN")
        return -std::numeric_limits<double>::min();
    if (str ==  "FLT_MIN")
        return std::numeric_limits<float>::min();
    if (str ==  "FLT_MAX")
        return std::numeric_limits<float>::max();
    if (str ==  "DBL_MIN")
        return std::numeric_limits<double>::min();
    if (str ==  "DBL_MAX")
        return std::numeric_limits<double>::max();
    return stod(str, NULL);
}

static void read_test_float_data() {
    string line, token;
    int i, lineno;

    uint32_t opcode, src1, src2, check_cr, check_fpscr;
    uint64_t dest_64;
    //float sfp_dest, sfp_src1, sfp_src2, sfp_src3;
    double dfp_src1, dfp_src2, dfp_src3;
    string rounding_mode;

    ifstream tf2stream("ppcfloattests.csv");
    if (!tf2stream.is_open()) {
        cout << "Could not open tests CSV file. Exiting..." << endl;
        return;
    }

    lineno = 0;

    while (getline(tf2stream, line)) {
        lineno++;

        if (line.empty() || !line.rfind("#", 0))
            continue; // skip empty/comment lines

        istringstream lnstream(line);

        vector<string> tokens;

        while (getline(lnstream, token, ',')) {
            tokens.push_back(token);
        }

        if (tokens.size() < 5) {
            cout << "Too few values in line " << lineno << ". Skipping..." << endl;
            continue;
        }

        opcode = (uint32_t)stoul(tokens[1], NULL, 16);

        src1        = 0;
        src2        = 0;
        check_cr    = 0;
        check_fpscr = 0;
        dfp_src1    = 0.0;
        dfp_src2    = 0.0;
        dfp_src3    = 0.0;
        dest_64     = 0;

        // switch to default rounding
        fesetround(FE_TONEAREST);

        for (i = 2; i < tokens.size(); i++) {
            if (tokens[i].rfind("frD=", 0) == 0) {
                dest_64 = stoull(tokens[i].substr(4), NULL, 16);
            } else if (tokens[i].rfind("frA=", 0) == 0) {
                dfp_src1 = double_from_string(tokens[i].substr(4));
            } else if (tokens[i].rfind("frB=", 0) == 0) {
                dfp_src2 = double_from_string(tokens[i].substr(4));
            } else if (tokens[i].rfind("frC=", 0) == 0) {
                dfp_src3 = double_from_string(tokens[i].substr(4));
            } else if (tokens[i].rfind("round=", 0) == 0) {
                rounding_mode = tokens[i].substr(6, 3);
            } else if (tokens[i].rfind("FPSCR=", 0) == 0) {
                check_fpscr = (uint32_t)stoul(tokens[i].substr(6), NULL, 16);
            } else if (tokens[i].rfind("CR=", 0) == 0) {
                check_cr = (uint32_t)stoul(tokens[i].substr(3), NULL, 16);
            } else {
                cout << "Unknown parameter " << tokens[i] << " in line " << lineno << ". Exiting..."
                     << endl;
                exit(0);
            }
        }

        if (rounding_mode.compare("RTN") == 0) {
            update_fpscr(0);
        } else if (rounding_mode.compare("RTZ") == 0) {
            update_fpscr(1);
        } else if (rounding_mode.compare("RPI") == 0) {
            update_fpscr(2);
        } else if (rounding_mode.compare("RNI") == 0) {
            update_fpscr(3);
        } else if (rounding_mode.compare("VEN") == 0) {
            update_fpscr(FPSCR::VE);
        } else {
            cout << "ILLEGAL ROUNDING METHOD: " << tokens[i] << " in line " << lineno
                 << ". Exiting..." << endl;
            exit(0);
        }

        ppc_state.gpr[3] = src1;
        ppc_state.gpr[4] = src2;

        ppc_state.fpr[3].dbl64_r = 0;
        ppc_state.fpr[4].dbl64_r = dfp_src1;
        ppc_state.fpr[5].dbl64_r = dfp_src2;
        ppc_state.fpr[6].dbl64_r = dfp_src3;

        ppc_state.cr = 0;

        ppc_main_opcode(ppc_opcode_grabber, opcode);

        ntested++;

        // switch to default rounding
        fesetround(FE_TONEAREST);

        if ((tokens[0].rfind("FCMP") && (ppc_state.fpr[3].int64_r != dest_64)) ||
            (ppc_state.fpscr != check_fpscr) ||
            (ppc_state.cr != check_cr)) {
            cout << "Mismatch: instr=" << tokens[0] << ", src1=" << scientific << dfp_src1
                 << ", src2=" << scientific << dfp_src2 << ", src3=" << scientific << dfp_src3 << endl;
            cout << "expected: dest=0x" << hex << dest_64 << ", FPSCR=0x" << hex << check_fpscr
                 << ", CR=0x"
                 << hex << check_cr << endl;
            cout << "got: dest=0x" << hex << ppc_state.fpr[3].int64_r << ", FPSCR=0x" << hex
                 << ppc_state.fpscr << ", CR=0x" << hex << ppc_state.cr << endl;
            cout << "Test file line #: " << dec << lineno << endl << endl;

            nfailed++;
        }
    }
}

#ifdef DPPC_ALTIVEC
// ------------------------------------------------------------------ AltiVec
// Hand-derived expectations; vectors are written in PowerPC element order.
static void vset(int r, const uint8_t (&b)[16]) { for (int i = 0; i < 16; i++) VEC_B(ppc_state.vr[r], i) = b[i]; }
static void vsetw(int r, uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3) {
    VEC_W(ppc_state.vr[r], 0) = w0; VEC_W(ppc_state.vr[r], 1) = w1;
    VEC_W(ppc_state.vr[r], 2) = w2; VEC_W(ppc_state.vr[r], 3) = w3;
}
static void vsetf(int r, float a, float b, float c, float d) {
    VEC_F(ppc_state.vr[r], 0) = a; VEC_F(ppc_state.vr[r], 1) = b;
    VEC_F(ppc_state.vr[r], 2) = c; VEC_F(ppc_state.vr[r], 3) = d;
}
static uint32_t vx(int xo, int d, int a, int b) { return (4u << 26) | (d << 21) | (a << 16) | (b << 11) | xo; }
static uint32_t va(int xo, int d, int a, int b, int c) { return (4u << 26) | (d << 21) | (a << 16) | (b << 11) | (c << 6) | xo; }
static void vcheck(const char* name, int r, const uint8_t (&exp)[16]) {
    ntested++;
    for (int i = 0; i < 16; i++) {
        if (VEC_B(ppc_state.vr[r], i) != exp[i]) {
            nfailed++;
            cout << "AltiVec " << name << " FAILED at byte " << i << ": got";
            for (int j = 0; j < 16; j++) cout << " " << hex << setw(2) << setfill('0') << (int)VEC_B(ppc_state.vr[r], j);
            cout << dec << endl;
            return;
        }
    }
}
static void vcheckw(const char* name, int r, uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3) {
    ntested++;
    uint32_t e[4] = {w0, w1, w2, w3};
    for (int i = 0; i < 4; i++) {
        if (VEC_W(ppc_state.vr[r], i) != e[i]) {
            nfailed++;
            cout << "AltiVec " << name << " FAILED: got " << hex;
            for (int j = 0; j < 4; j++) cout << " " << VEC_W(ppc_state.vr[r], j);
            cout << dec << endl;
            return;
        }
    }
}
static void check(const char* name, bool ok) { ntested++; if (!ok) { nfailed++; cout << "AltiVec " << name << " FAILED" << endl; } }
static void run(uint32_t op) { ppc_main_opcode(ppc_opcode_grabber, op); }

static void altivec_tests() {
    is_601 = false;
    is_altivec = true;
    initialize_ppc_opcode_table();
    ppc_msr_did_change(ppc_state.msr, ppc_state.msr | MSR::VEC, false);
    ppc_state.vscr = VSCR::NJ;

    uint8_t seqA[16], seqB[16];
    for (int i = 0; i < 16; i++) { seqA[i] = i; seqB[i] = 16 + i; }
    vset(1, seqA); vset(2, seqB);

    { uint8_t c[16] = {0x1F,0x00,0x11,0x02,0x13,0x04,0x15,0x06,0x37,0x08,0x19,0x0A,0x1B,0xEC,0x1D,0x0E};
      vset(3, c); run(va(43, 4, 1, 2, 3));
      uint8_t e[16]; for (int i = 0; i < 16; i++) e[i] = c[i] & 31; vcheck("vperm", 4, e); }
    { run(va(44, 5, 1, 2, 3 /*SH=3*/)); uint8_t e[16]; for (int i = 0; i < 16; i++) e[i] = i + 3; vcheck("vsldoi", 5, e); }
    { run(vx(12, 6, 1, 2)); uint8_t e[16]; for (int i = 0; i < 8; i++) { e[2*i] = i; e[2*i+1] = 16+i; } vcheck("vmrghb", 6, e); }
    { run(vx(268, 6, 1, 2)); uint8_t e[16]; for (int i = 0; i < 8; i++) { e[2*i] = 8+i; e[2*i+1] = 24+i; } vcheck("vmrglb", 6, e); }
    { run(vx(140, 6, 1, 2)); uint8_t e[16] = {0,1,2,3,16,17,18,19,4,5,6,7,20,21,22,23}; vcheck("vmrghw", 6, e); }
    { run(vx(14, 6, 1, 2)); uint8_t e[16]; for (int i = 0; i < 8; i++) { e[i] = 2*i+1; e[8+i] = 17+2*i; } vcheck("vpkuhum", 6, e); }
    { run(vx(524, 6, 5, 2)); uint8_t e[16]; for (auto& x : e) x = 21; vcheck("vspltb", 6, e); }
    { run(vx(908, 6, 0x1D, 0)); vcheckw("vspltisw", 6, 0xFFFFFFFD, 0xFFFFFFFD, 0xFFFFFFFD, 0xFFFFFFFD); }
    { uint8_t b[16] = {0x80,0x7F,1,0xFE,0,0,0,0, 9,9,9,9,9,9,9,9}; vset(7, b); run(vx(526, 6, 0, 7));
      uint8_t e[16] = {0xFF,0x80,0x00,0x7F,0x00,0x01,0xFF,0xFE,0,0,0,0,0,0,0,0}; vcheck("vupkhsb", 6, e); }
    { ppc_state.gpr[5] = 0x1003; run((31u << 26) | (6 << 21) | (0 << 16) | (5 << 11) | (6 << 1));
      uint8_t e[16]; for (int i = 0; i < 16; i++) e[i] = 3 + i; vcheck("lvsl", 6, e);
      run((31u << 26) | (6 << 21) | (0 << 16) | (5 << 11) | (38 << 1));
      for (int i = 0; i < 16; i++) e[i] = 13 + i; vcheck("lvsr", 6, e); }
    { uint8_t a[16], b[16]; for (int i = 0; i < 16; i++) { a[i] = 0xF0; b[i] = i == 0 ? 0x20 : 1; }
      vset(8, a); vset(9, b); ppc_state.vscr = VSCR::NJ; run(vx(512, 6, 8, 9));
      uint8_t e[16]; for (int i = 0; i < 16; i++) e[i] = i == 0 ? 0xFF : 0xF1; vcheck("vaddubs", 6, e);
      check("vaddubs sets SAT", ppc_state.vscr & VSCR::SAT);
      run(vx(1540, 10, 0, 0)); vcheckw("mfvscr", 10, 0, 0, 0, VSCR::NJ | VSCR::SAT);
      vsetw(11, 0, 0, 0, VSCR::NJ); run(vx(1604, 0, 0, 11)); check("mtvscr", ppc_state.vscr == VSCR::NJ); }
    { ppc_state.cr = 0; run(vx(134 | (1 << 10), 6, 1, 1)); check("vcmpequw. all true -> CR6=8", (ppc_state.cr & 0xF0) == 0x80);
      run(vx(134 | (1 << 10), 6, 1, 2)); check("vcmpequw. all false -> CR6=2", (ppc_state.cr & 0xF0) == 0x20);
      vcheckw("vcmpequw. mask", 6, 0, 0, 0, 0); }
    { vsetw(12, 1, 2, 3, 4); vsetw(13, 0, 10, 0, 20);
      run(vx(1928, 6, 12, 13)); vcheckw("vsumsws", 6, 0, 0, 0, 30);
      run(vx(1672, 6, 12, 13)); vcheckw("vsum2sws", 6, 0, 13, 0, 27); }
    { uint8_t a[16], b[16]; for (int i = 0; i < 16; i++) { a[i] = 2; b[i] = 3; }
      vset(14, a); vset(15, b); vsetw(16, 1, 2, 3, 4); run(va(36, 6, 14, 15, 16));
      vcheckw("vmsumubm", 6, 25, 26, 27, 28); }
    { uint8_t b[16] = {0}; b[15] = 2 << 3; vset(17, b); run(vx(1036, 6, 1, 17));
      uint8_t e[16]; for (int i = 0; i < 16; i++) e[i] = i < 14 ? i + 2 : 0; vcheck("vslo", 6, e);
      run(vx(1100, 6, 1, 17)); for (int i = 0; i < 16; i++) e[i] = i < 2 ? 0 : i - 2; vcheck("vsro", 6, e); }
    { uint8_t a[16] = {0}; a[15] = 0x81; a[0] = 0x40; vset(18, a); uint8_t b[16] = {0}; b[15] = 1; vset(19, b);
      run(vx(452, 6, 18, 19)); uint8_t e[16] = {0}; e[0] = 0x80; e[14] = 0x01; e[15] = 0x02; vcheck("vsl", 6, e);
      run(vx(708, 6, 18, 19)); uint8_t f[16] = {0}; f[0] = 0x20; f[15] = 0x40; vcheck("vsr", 6, f); }
    { vsetf(20, 2.0f, -1.0f, 0.5f, 10.0f); vsetf(21, 1.0f, 1.0f, 1.0f, 1.0f); vsetf(22, 3.0f, 3.0f, 4.0f, 0.0f);
      run(va(46, 6, 20, 21, 22)); // vmaddfp vD = vA*vC + vB
      check("vmaddfp", VEC_F(ppc_state.vr[6], 0) == 7.0f && VEC_F(ppc_state.vr[6], 1) == -2.0f &&
                       VEC_F(ppc_state.vr[6], 2) == 3.0f && VEC_F(ppc_state.vr[6], 3) == 1.0f);
      run(va(47, 6, 20, 21, 22)); // vnmsubfp vD = -(vA*vC - vB)
      check("vnmsubfp", VEC_F(ppc_state.vr[6], 0) == -5.0f && VEC_F(ppc_state.vr[6], 1) == 4.0f &&
                        VEC_F(ppc_state.vr[6], 2) == -1.0f && VEC_F(ppc_state.vr[6], 3) == 1.0f);
      run(vx(10, 6, 20, 21)); check("vaddfp", VEC_F(ppc_state.vr[6], 0) == 3.0f && VEC_F(ppc_state.vr[6], 3) == 11.0f); }
    { vsetf(23, 1.5f, 3e9f, -2.75f, -3e9f); ppc_state.vscr = 0;
      run(vx(970, 6, 1, 23)); vcheckw("vctsxs", 6, 3, 0x7FFFFFFF, (uint32_t)-5, 0x80000000);
      check("vctsxs sets SAT", ppc_state.vscr & VSCR::SAT);
      vsetw(24, 3, (uint32_t)-4, 1, 0); run(vx(842, 6, 1, 24));
      check("vcfsx", VEC_F(ppc_state.vr[6], 0) == 1.5f && VEC_F(ppc_state.vr[6], 1) == -2.0f && VEC_F(ppc_state.vr[6], 2) == 0.5f); }
    { vsetw(25, 0x01FFFFFF, 0x00080808, 0, 0); vsetw(26, 0, 0, 0, 0x01000000); run(vx(782, 6, 25, 26));
      uint8_t e[16] = {0xFF,0xFF,0x04,0x21,0,0,0,0, 0,0,0,0,0,0,0x80,0x00}; vcheck("vpkpx", 6, e); }
    { uint8_t b[16]; for (auto& x : b) x = 2; vset(27, b);
      run(vx(520, 6, 1, 27)); uint8_t e[16]; for (int i = 0; i < 8; i++) { uint16_t v = (2 * i) * 2; e[2*i] = v >> 8; e[2*i+1] = v; } vcheck("vmuleub", 6, e);
      run(vx(8, 6, 1, 27)); for (int i = 0; i < 8; i++) { uint16_t v = (2 * i + 1) * 2; e[2*i] = v >> 8; e[2*i+1] = v; } vcheck("vmuloub", 6, e); }
    { // vsel: bits from b where c is set
      vsetw(28, 0xFFFF0000, 0x12345678, 0, 0xAAAAAAAA); vsetw(29, 0x0000FFFF, 0x87654321, 0xFFFFFFFF, 0x55555555);
      vsetw(30, 0x00FF00FF, 0xFFFFFFFF, 0x0F0F0F0F, 0x0000FFFF); run(va(42, 6, 28, 29, 30));
      vcheckw("vsel", 6, 0xFF0000FF, 0x87654321, 0x0F0F0F0F, 0xAAAA5555); }
    { // AltiVec unavailable when MSR[VEC] = 0 (test harness handler clears power_on)
      ppc_msr_did_change(ppc_state.msr, ppc_state.msr & ~MSR::VEC, false);
      power_on = true; run(vx(0, 6, 1, 2)); check("vector unavailable raised", !power_on);
      power_on = true;
      ppc_msr_did_change(ppc_state.msr, ppc_state.msr | MSR::VEC, false); }
}
#endif

extern "C" int risu_main(int argc, char **argv);

int main(int argc, char* argv[]) {
    if (argc > 2 && !strcmp(argv[1], "--risu")) {
        doing_risu = true;
        return risu_main(argc - 1, &argv[1]);
    }

    is_601 = true;
    initialize_ppc_opcode_table(); //kludge
    // MPC601 sets MSR[ME] bit during hard reset / Power-On.
    // Also set MSR[FP] bit so we can test FPU instructions.
    int new_msr = (MSR::ME | MSR::IP | MSR::FP);
    ppc_msr_did_change(ppc_state.msr, new_msr, false);

    cout << "Running DingusPPC emulator tests..." << endl << endl;

    ntested = 0;
    nfailed = 0;

    cout << "Testing XER[OV] updating..." << endl << endl;

    xer_update_test();

    cout << endl << "Testing integer instructions:" << endl;

    read_test_data();

    cout << endl << "Float IEEE suport: " << (bool)std::numeric_limits<float>::is_iec559 << endl;
    cout << endl << "Double IEEE suport: " << (bool)std::numeric_limits<double>::is_iec559 << endl;

    cout << endl << "Testing floating point instructions:" << endl;

    read_test_float_data();

#ifdef DPPC_ALTIVEC
    cout << endl << "Testing AltiVec instructions:" << endl;
    altivec_tests();
#endif

    cout << "... completed." << endl;
    cout << "--> Tested instructions: " << dec << ntested << endl;
    cout << "--> Failed: " << dec << nfailed << endl << endl;

    cout << "Running PPC disassembler tests..." << endl << endl;

    return test_ppc_disasm();
}
