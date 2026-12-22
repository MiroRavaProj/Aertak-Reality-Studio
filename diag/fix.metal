#include <metal_stdlib>
#include <metal_math>
#include <metal_texture>
using namespace metal;
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)

struct df64_0
{
    float hi_0;
    float lo_0;
};


df64_0 x24init_0(float h_0)
{

    thread df64_0 _S1;

    (&_S1)->hi_0 = h_0;

    (&_S1)->lo_0 = 0.0;

    return _S1;
}


uint pcgHash_0(uint v_0)
{
    uint state_0 = v_0 * 747796405U + 2891336453U;
    uint word_0 = ((state_0 >> ((state_0 >> 28U) + 4U)) ^ state_0) * 277803737U;
    return (word_0 >> 22U) ^ word_0;
}


df64_0 x24init_1(uint h_1)
{
    uint hp_0 = h_1 & 4294963200U;
    float a_0 = float(hp_0);

    float b_0 = float(h_1 - hp_0);

    thread df64_0 _S2;



    float _S3 = a_0 + b_0;

    (&_S2)->hi_0 = _S3;
    (&_S2)->lo_0 = b_0 - (_S3 - a_0);

    return _S2;
}


float2 df64_two_prod_0(float a_1, float b_1)
{
    ;

    float _S4 = a_1 * b_1;

    return float2(_S4, fma(a_1, b_1, - _S4));
}


float2 df64_fast_two_sum_0(float a_2, float b_2)
{
    ;

    float _S5 = a_2 + b_2;
    ;

    float _S6 = _S5 - a_2;

    ;
    return float2(_S5, b_2 - _S6);
}


df64_0 df64_x24init_0(float h_2, float l_0)
{

    thread df64_0 _S7;

    (&_S7)->hi_0 = h_2;

    (&_S7)->lo_0 = l_0;

    return _S7;
}

df64_0 df64_make_0(float hi_1, float lo_1)
{

    return df64_x24init_0(hi_1, lo_1);
}


df64_0 df64_renorm_0(float hi_2, float lo_2)
{
    float2 s_0 = df64_fast_two_sum_0(hi_2, lo_2);
    return df64_make_0(s_0.x, s_0.y);
}


df64_0 df64_mul_f_0(const df64_0 thread* x_0, float y_0)
{
    float2 p_0 = df64_two_prod_0(x_0->hi_0, y_0);

    df64_0 _S8 = df64_renorm_0(p_0.x, p_0.y + x_0->lo_0 * y_0);

    return _S8;
}


df64_0 df64_neg_0(const df64_0 thread* x_1)
{

    return df64_make_0(- x_1->hi_0, - x_1->lo_0);
}


df64_0 df64_neg_1(const df64_0 thread* x_2)
{

    return df64_make_0(- x_2->hi_0, - x_2->lo_0);
}


float2 df64_two_sum_0(float a_3, float b_3)
{
    ;

    float _S9 = a_3 + b_3;
    ;

    float _S10 = _S9 - a_3;
    ;

    float _S11 = _S9 - _S10;

    ;

    float _S12 = a_3 - _S11;

    ;

    float _S13 = b_3 - _S10;

    ;
    return float2(_S9, _S12 + _S13);
}


df64_0 df64_add_0(const df64_0 thread* x_3, const df64_0 thread* y_1)
{
    float2 s_1 = df64_two_sum_0(x_3->hi_0, y_1->hi_0);
    float2 t_0 = df64_two_sum_0(x_3->lo_0, y_1->lo_0);

    float2 v_1 = df64_fast_two_sum_0(s_1.x, s_1.y + t_0.x);

    df64_0 _S14 = df64_renorm_0(v_1.x, t_0.y + v_1.y);

    return _S14;
}


df64_0 df64_add_1(const df64_0 thread* x_4, const df64_0 thread* y_2)
{
    float2 s_2 = df64_two_sum_0(x_4->hi_0, y_2->hi_0);
    float2 t_1 = df64_two_sum_0(x_4->lo_0, y_2->lo_0);

    float2 v_2 = df64_fast_two_sum_0(s_2.x, s_2.y + t_1.x);

    df64_0 _S15 = df64_renorm_0(v_2.x, t_1.y + v_2.y);

    return _S15;
}


df64_0 df64_sub_0(const df64_0 thread* x_5, const df64_0 thread* y_3)
{

    df64_0 _S16 = df64_neg_0(y_3);

    thread df64_0 _S17 = _S16;

    df64_0 _S18 = df64_add_0(x_5, &_S17);

    return _S18;
}


df64_0 df64_sub_1(const df64_0 thread* x_6, const df64_0 thread* y_4)
{

    df64_0 _S19 = df64_neg_0(y_4);

    thread df64_0 _S20 = _S19;

    df64_0 _S21 = df64_add_0(x_6, &_S20);

    return _S21;
}


df64_0 df64_add_f_0(const df64_0 thread* x_7, float y_5)
{
    float2 s_3 = df64_two_sum_0(x_7->hi_0, y_5);

    df64_0 _S22 = df64_renorm_0(s_3.x, s_3.y + x_7->lo_0);

    return _S22;
}


df64_0 df64_div_0(const df64_0 thread* x_8, const df64_0 thread* y_6)
{

    float _S23 = y_6->hi_0;

    float q_0 = x_8->hi_0 / y_6->hi_0;

    df64_0 _S24 = df64_mul_f_0(y_6, q_0);

    thread df64_0 _S25 = _S24;

    df64_0 _S26 = df64_sub_0(x_8, &_S25);



    float dq_0 = _S26.hi_0 / _S23;

    thread df64_0 _S27 = df64_make_0(q_0, 0.0);

    df64_0 _S28 = df64_add_f_0(&_S27, dq_0);
    df64_0 _S29 = df64_make_0(0.0, _S26.lo_0 / _S23);

    thread df64_0 _S30 = _S28;

    thread df64_0 _S31 = _S29;

    df64_0 _S32 = df64_add_0(&_S30, &_S31);

    return _S32;
}


df64_0 _0(const df64_0 thread* x_9, const df64_0 thread* y_7)
{

    df64_0 _S33 = df64_div_0(x_9, y_7);

    return _S33;
}


df64_0 _1(const df64_0 thread* x_10, const df64_0 thread* y_8)
{

    df64_0 _S34 = df64_div_0(x_10, y_8);

    return _S34;
}


df64_0 uniform01_0(uint seed_0, uint stream_0, uint set_0, uint counter_0)
{

    df64_0 _S35 = x24init_0(4.294967296e+09);

    thread df64_0 _S36 = x24init_1(pcgHash_0((pcgHash_0((pcgHash_0(seed_0 + stream_0)) ^ set_0)) ^ counter_0));

    thread df64_0 _S37 = _S35;

    df64_0 _S38 = _0(&_S36, &_S37);

    return _S38;
}


df64_0 df64_mul_0(const df64_0 thread* x_11, const df64_0 thread* y_9)
{
    float2 p_1 = df64_two_prod_0(x_11->hi_0, y_9->hi_0);

    df64_0 _S39 = df64_renorm_0(p_1.x, p_1.y + fma(x_11->hi_0, y_9->lo_0, fma(x_11->lo_0, y_9->hi_0, x_11->lo_0 * y_9->lo_0)));

    return _S39;
}


df64_0 df64_mul_1(const df64_0 constant* x_12, const df64_0 thread* y_10)
{
    float2 p_2 = df64_two_prod_0(x_12->hi_0, y_10->hi_0);

    df64_0 _S40 = df64_renorm_0(p_2.x, p_2.y + fma(x_12->hi_0, y_10->lo_0, fma(x_12->lo_0, y_10->hi_0, x_12->lo_0 * y_10->lo_0)));

    return _S40;
}


df64_0 x2A_0(const df64_0 thread* x_13, const df64_0 thread* y_11)
{

    df64_0 _S41 = df64_mul_0(x_13, y_11);

    return _S41;
}


df64_0 x2A_1(const df64_0 thread* x_14, const df64_0 thread* y_12)
{

    df64_0 _S42 = df64_mul_0(x_14, y_12);

    return _S42;
}


df64_0 x2A_2(const df64_0 constant* x_15, const df64_0 thread* y_13)
{

    df64_0 _S43 = df64_mul_1(x_15, y_13);

    return _S43;
}


uint x24init_2(const df64_0 thread* x_16)
{
    float h_3 = floor(x_16->hi_0);
    uint _S44 = uint(h_3);

    float _S45;

    if(h_3 == (x_16->hi_0))
    {

        _S45 = floor(x_16->lo_0);

    }
    else
    {

        _S45 = 0.0;

    }

    return _S44 + uint(int(_S45));
}


uint2 hypothesisPair_0(uint h_4, uint n_0, uint seed_1, uint stream_1, uint set_1)
{

    uint j_0;

    if(n_0 <= 15U)
    {

        j_0 = 1U;


        for(;;)
        {

            uint _S46 = j_0 + 1U;

            if((_S46 * j_0 / 2U) <= h_4)
            {
            }
            else
            {

                break;
            }

            j_0 = _S46;

        }

        return uint2(h_4 - j_0 * (j_0 - 1U) / 2U, j_0);
    }
    uint _S47 = 2U * h_4;

    df64_0 _S48 = uniform01_0(seed_1, stream_1, set_1, _S47);

    df64_0 _S49 = x24init_1(n_0);

    thread df64_0 _S50 = _S48;

    thread df64_0 _S51 = _S49;

    df64_0 _S52 = x2A_0(&_S50, &_S51);

    thread df64_0 _S53 = _S52;

    uint _S54 = x24init_2(&_S53);
    df64_0 _S55 = uniform01_0(seed_1, stream_1, set_1, _S47 + 1U);

    df64_0 _S56 = x24init_1(n_0 - 1U);

    thread df64_0 _S57 = _S55;

    thread df64_0 _S58 = _S56;

    df64_0 _S59 = x2A_0(&_S57, &_S58);

    thread df64_0 _S60 = _S59;

    uint _S61 = x24init_2(&_S60);
    if(_S61 >= _S54)
    {

        j_0 = 1U;

    }
    else
    {

        j_0 = 0U;

    }
    return uint2(_S54, _S61 + j_0);
}


struct df64_3_0
{
    df64_0 x_17;
    df64_0 y_14;
    df64_0 z_0;
};


df64_3_0 df64_3_x24init_0(const df64_0 thread* x_18, const df64_0 thread* y_15, const df64_0 thread* z_1)
{

    thread df64_3_0 _S62;

    (&_S62)->x_17 = *x_18;

    (&_S62)->y_14 = *y_15;

    (&_S62)->z_0 = *z_1;

    return _S62;
}


struct Pose64_0
{
    df64_3_0 r0_0;
    df64_3_0 r1_0;
    df64_3_0 r2_0;
    df64_3_0 t_2;
};


Pose64_0 loadPose64_0(df64_0 device* poses_0, uint image_0)
{
    uint b_4 = image_0 * 12U;
    thread Pose64_0 p_3;
    df64_0 _S63 = poses_0[b_4 + 1U];

    df64_0 _S64 = poses_0[b_4 + 2U];

    thread df64_0 _S65 = poses_0[b_4];

    thread df64_0 _S66 = _S63;

    thread df64_0 _S67 = _S64;

    df64_3_0 _S68 = df64_3_x24init_0(&_S65, &_S66, &_S67);

    (&p_3)->r0_0 = _S68;
    df64_0 _S69 = poses_0[b_4 + 4U];

    df64_0 _S70 = poses_0[b_4 + 5U];

    thread df64_0 _S71 = poses_0[b_4 + 3U];

    thread df64_0 _S72 = _S69;

    thread df64_0 _S73 = _S70;

    df64_3_0 _S74 = df64_3_x24init_0(&_S71, &_S72, &_S73);

    (&p_3)->r1_0 = _S74;
    df64_0 _S75 = poses_0[b_4 + 7U];

    df64_0 _S76 = poses_0[b_4 + 8U];

    thread df64_0 _S77 = poses_0[b_4 + 6U];

    thread df64_0 _S78 = _S75;

    thread df64_0 _S79 = _S76;

    df64_3_0 _S80 = df64_3_x24init_0(&_S77, &_S78, &_S79);

    (&p_3)->r2_0 = _S80;
    df64_0 _S81 = poses_0[b_4 + 10U];

    df64_0 _S82 = poses_0[b_4 + 11U];

    thread df64_0 _S83 = poses_0[b_4 + 9U];

    thread df64_0 _S84 = _S81;

    thread df64_0 _S85 = _S82;

    df64_3_0 _S86 = df64_3_x24init_0(&_S83, &_S84, &_S85);

    (&p_3)->t_2 = _S86;
    return p_3;
}




df64_3_0 loadD3_0(df64_0 device* b_5, uint i_0)
{

    uint _S87 = 3U * i_0;

    df64_0 _S88 = b_5[_S87 + 1U];

    df64_0 _S89 = b_5[_S87 + 2U];

    thread df64_0 _S90 = b_5[_S87];

    thread df64_0 _S91 = _S88;

    thread df64_0 _S92 = _S89;

    df64_3_0 _S93 = df64_3_x24init_0(&_S90, &_S91, &_S92);

    return _S93;
}


struct df64_2_0
{
    df64_0 x_19;
    df64_0 y_16;
};


df64_2_0 df64_2_x24init_0(const df64_0 thread* x_20, const df64_0 thread* y_17)
{

    thread df64_2_0 _S94;

    (&_S94)->x_19 = *x_20;

    (&_S94)->y_16 = *y_17;

    return _S94;
}




df64_2_0 df64_3_xy_get_0(const df64_3_0 thread* this_0)
{

    df64_2_0 _S95 = df64_2_x24init_0(&this_0->x_17, &this_0->y_14);

    return _S95;
}


df64_2_0 _2(const df64_2_0 thread* a_4, const df64_0 thread* s_4)
{

    df64_0 _S96 = _1(&a_4->x_19, s_4);

    df64_0 _S97 = _1(&a_4->y_16, s_4);

    thread df64_0 _S98 = _S96;

    thread df64_0 _S99 = _S97;

    df64_2_0 _S100 = df64_2_x24init_0(&_S98, &_S99);

    return _S100;
}


struct df64_4_0
{
    df64_0 x_21;
    df64_0 y_18;
    df64_0 z_2;
    df64_0 w_0;
};


df64_4_0 df64_4_x24init_0(const df64_3_0 thread* xyz_0, const df64_0 thread* w_1)
{

    thread df64_4_0 _S101;

    (&_S101)->x_21 = xyz_0->x_17;

    (&_S101)->y_18 = xyz_0->y_14;

    (&_S101)->z_2 = xyz_0->z_0;

    (&_S101)->w_0 = *w_1;

    return _S101;
}


df64_4_0 df64_4_x24init_1(const df64_0 thread* x_22, const df64_0 thread* y_19, const df64_0 thread* z_3, const df64_0 thread* w_2)
{

    thread df64_4_0 _S102;

    (&_S102)->x_21 = *x_22;

    (&_S102)->y_18 = *y_19;

    (&_S102)->z_2 = *z_3;

    (&_S102)->w_0 = *w_2;

    return _S102;
}


df64_4_0 x2A_3(const df64_0 thread* s_5, const df64_4_0 thread* a_5)
{

    df64_0 _S103 = x2A_1(&a_5->x_21, s_5);

    df64_0 _S104 = x2A_1(&a_5->y_18, s_5);

    df64_0 _S105 = x2A_1(&a_5->z_2, s_5);

    df64_0 _S106 = x2A_1(&a_5->w_0, s_5);

    thread df64_0 _S107 = _S103;

    thread df64_0 _S108 = _S104;

    thread df64_0 _S109 = _S105;

    thread df64_0 _S110 = _S106;

    df64_4_0 _S111 = df64_4_x24init_1(&_S107, &_S108, &_S109, &_S110);

    return _S111;
}


df64_0 x2D_0(const df64_0 thread* x_23, const df64_0 thread* y_20)
{

    df64_0 _S112 = df64_sub_1(x_23, y_20);

    return _S112;
}


df64_4_0 x2D_1(const df64_4_0 thread* a_6, const df64_4_0 thread* b_6)
{

    df64_0 _S113 = x2D_0(&a_6->x_21, &b_6->x_21);

    df64_0 _S114 = x2D_0(&a_6->y_18, &b_6->y_18);

    df64_0 _S115 = x2D_0(&a_6->z_2, &b_6->z_2);

    df64_0 _S116 = x2D_0(&a_6->w_0, &b_6->w_0);

    thread df64_0 _S117 = _S113;

    thread df64_0 _S118 = _S114;

    thread df64_0 _S119 = _S115;

    thread df64_0 _S120 = _S116;

    df64_4_0 _S121 = df64_4_x24init_1(&_S117, &_S118, &_S119, &_S120);

    return _S121;
}


df64_0 x2B_0(const df64_0 thread* x_24, const df64_0 thread* y_21)
{

    df64_0 _S122 = df64_add_1(x_24, y_21);

    return _S122;
}


void x2Bx3D_0(df64_0 thread* x_25, const df64_0 thread* y_22)
{

    thread df64_0 _S123 = *x_25;

    df64_0 _S124 = x2B_0(&_S123, y_22);

    *x_25 = _S124;

    return;
}


void addOuter_0(array<df64_0, int(10)> thread* m_0, const df64_4_0 thread* r_0)
{

    df64_0 _S125 = x2A_1(&r_0->x_21, &r_0->x_21);

    thread df64_0 _S126 = _S125;

    x2Bx3D_0(&(*m_0)[int(0)], &_S126);

    df64_0 _S127 = x2A_1(&r_0->x_21, &r_0->y_18);

    thread df64_0 _S128 = _S127;

    x2Bx3D_0(&(*m_0)[int(1)], &_S128);

    df64_0 _S129 = x2A_1(&r_0->x_21, &r_0->z_2);

    thread df64_0 _S130 = _S129;

    x2Bx3D_0(&(*m_0)[int(2)], &_S130);

    df64_0 _S131 = x2A_1(&r_0->x_21, &r_0->w_0);

    thread df64_0 _S132 = _S131;

    x2Bx3D_0(&(*m_0)[int(3)], &_S132);

    df64_0 _S133 = x2A_1(&r_0->y_18, &r_0->y_18);

    thread df64_0 _S134 = _S133;

    x2Bx3D_0(&(*m_0)[int(4)], &_S134);

    df64_0 _S135 = x2A_1(&r_0->y_18, &r_0->z_2);

    thread df64_0 _S136 = _S135;

    x2Bx3D_0(&(*m_0)[int(5)], &_S136);

    df64_0 _S137 = x2A_1(&r_0->y_18, &r_0->w_0);

    thread df64_0 _S138 = _S137;

    x2Bx3D_0(&(*m_0)[int(6)], &_S138);

    df64_0 _S139 = x2A_1(&r_0->z_2, &r_0->z_2);

    thread df64_0 _S140 = _S139;

    x2Bx3D_0(&(*m_0)[int(7)], &_S140);

    df64_0 _S141 = x2A_1(&r_0->z_2, &r_0->w_0);

    thread df64_0 _S142 = _S141;

    x2Bx3D_0(&(*m_0)[int(8)], &_S142);

    df64_0 _S143 = x2A_1(&r_0->w_0, &r_0->w_0);

    thread df64_0 _S144 = _S143;

    x2Bx3D_0(&(*m_0)[int(9)], &_S144);

    return;
}


uint symIndex_0(uint i_1, uint j_1)
{
    uint _S145 = min(i_1, j_1);
    return _S145 * 4U - _S145 * (_S145 + 1U) / 2U + max(i_1, j_1);
}


bool df64_eq_0(const df64_0 thread* x_26, const df64_0 thread* y_23)
{

    bool _S146;

    if((x_26->hi_0) == (y_23->hi_0))
    {

        _S146 = (x_26->lo_0) == (y_23->lo_0);

    }
    else
    {

        _S146 = false;

    }

    return _S146;
}


bool x3Dx3D_0(const df64_0 thread* x_27, const df64_0 thread* y_24)
{

    bool _S147 = df64_eq_0(x_27, y_24);

    return _S147;
}


bool dfinite_0(const df64_0 thread* a_7)
{

    df64_0 _S148 = x2D_0(a_7, a_7);

    df64_0 _S149 = x24init_0(0.0);

    thread df64_0 _S150 = _S148;

    thread df64_0 _S151 = _S149;

    bool _S152 = x3Dx3D_0(&_S150, &_S151);

    return _S152;
}


bool df64_gt_0(const df64_0 thread* x_28, const df64_0 thread* y_25)
{

    float _S153 = x_28->hi_0;

    float _S154 = y_25->hi_0;

    bool _S155;

    if((x_28->hi_0) > (y_25->hi_0))
    {

        _S155 = true;

    }
    else
    {

        if(_S153 == _S154)
        {

            _S155 = (x_28->lo_0) > (y_25->lo_0);

        }
        else
        {

            _S155 = false;

        }

    }

    return _S155;
}


bool x3E_0(const df64_0 thread* x_29, const df64_0 thread* y_26)
{

    bool _S156 = df64_gt_0(x_29, y_26);

    return _S156;
}


bool df64_lt_0(const df64_0 thread* x_30, const df64_0 thread* y_27)
{

    float _S157 = x_30->hi_0;

    float _S158 = y_27->hi_0;

    bool _S159;

    if((x_30->hi_0) < (y_27->hi_0))
    {

        _S159 = true;

    }
    else
    {

        if(_S157 == _S158)
        {

            _S159 = (x_30->lo_0) < (y_27->lo_0);

        }
        else
        {

            _S159 = false;

        }

    }

    return _S159;
}


bool x3C_0(const df64_0 thread* x_31, const df64_0 thread* y_28)
{

    bool _S160 = df64_lt_0(x_31, y_28);

    return _S160;
}


bool x3C_1(const df64_0 thread* x_32, const df64_0 thread* y_29)
{

    bool _S161 = df64_lt_0(x_32, y_29);

    return _S161;
}


df64_0 x2D_2(const df64_0 thread* x_33)
{

    df64_0 _S162 = df64_neg_1(x_33);

    return _S162;
}


df64_0 dabs_0(const df64_0 thread* a_8)
{

    thread df64_0 _S163 = x24init_0(0.0);

    bool _S164 = x3C_0(a_8, &_S163);

    df64_0 _S165;

    if(_S164)
    {

        df64_0 _S166 = x2D_2(a_8);

        _S165 = _S166;

    }
    else
    {

        _S165 = *a_8;

    }

    return _S165;
}


bool df64_le_0(const df64_0 thread* x_34, const df64_0 constant* y_30)
{

    float _S167 = x_34->hi_0;

    float _S168 = y_30->hi_0;

    bool _S169;

    if((x_34->hi_0) < (y_30->hi_0))
    {

        _S169 = true;

    }
    else
    {

        if(_S167 == _S168)
        {

            _S169 = (x_34->lo_0) <= (y_30->lo_0);

        }
        else
        {

            _S169 = false;

        }

    }

    return _S169;
}


bool df64_le_1(const df64_0 thread* x_35, const df64_0 thread* y_31)
{

    float _S170 = x_35->hi_0;

    float _S171 = y_31->hi_0;

    bool _S172;

    if((x_35->hi_0) < (y_31->hi_0))
    {

        _S172 = true;

    }
    else
    {

        if(_S170 == _S171)
        {

            _S172 = (x_35->lo_0) <= (y_31->lo_0);

        }
        else
        {

            _S172 = false;

        }

    }

    return _S172;
}


bool x3Cx3D_0(const df64_0 thread* x_36, const df64_0 constant* y_32)
{

    bool _S173 = df64_le_0(x_36, y_32);

    return _S173;
}


bool x3Cx3D_1(const df64_0 thread* x_37, const df64_0 thread* y_33)
{

    bool _S174 = df64_le_1(x_37, y_33);

    return _S174;
}


float x24init_3(const df64_0 thread* x_38)
{

    return x_38->hi_0;
}


df64_0 invSqrt_0(const df64_0 thread* a_9)
{

    float _S175 = x24init_3(a_9);

    df64_0 _S176 = x24init_0(rsqrt(_S175));


    df64_0 _S177 = x24init_0(1.5);

    df64_0 _S178 = x24init_0(0.5);

    thread df64_0 _S179 = _S178;

    df64_0 _S180 = x2A_1(&_S179, a_9);

    thread df64_0 _S181 = _S180;

    thread df64_0 _S182 = _S176;

    df64_0 _S183 = x2A_1(&_S181, &_S182);

    thread df64_0 _S184 = _S183;

    thread df64_0 _S185 = _S176;

    df64_0 _S186 = x2A_1(&_S184, &_S185);

    thread df64_0 _S187 = _S177;

    thread df64_0 _S188 = _S186;

    df64_0 _S189 = x2D_0(&_S187, &_S188);

    thread df64_0 _S190 = _S176;

    thread df64_0 _S191 = _S189;

    df64_0 _S192 = x2A_1(&_S190, &_S191);

    thread df64_0 _S193 = _S178;

    df64_0 _S194 = x2A_1(&_S193, a_9);

    thread df64_0 _S195 = _S194;

    thread df64_0 _S196 = _S192;

    df64_0 _S197 = x2A_1(&_S195, &_S196);

    thread df64_0 _S198 = _S197;

    thread df64_0 _S199 = _S192;

    df64_0 _S200 = x2A_1(&_S198, &_S199);

    thread df64_0 _S201 = _S177;

    thread df64_0 _S202 = _S200;

    df64_0 _S203 = x2D_0(&_S201, &_S202);

    thread df64_0 _S204 = _S192;

    thread df64_0 _S205 = _S203;

    df64_0 _S206 = x2A_1(&_S204, &_S205);

    thread df64_0 _S207 = _S178;

    df64_0 _S208 = x2A_1(&_S207, a_9);

    thread df64_0 _S209 = _S208;

    thread df64_0 _S210 = _S206;

    df64_0 _S211 = x2A_1(&_S209, &_S210);

    thread df64_0 _S212 = _S211;

    thread df64_0 _S213 = _S206;

    df64_0 _S214 = x2A_1(&_S212, &_S213);

    thread df64_0 _S215 = _S177;

    thread df64_0 _S216 = _S214;

    df64_0 _S217 = x2D_0(&_S215, &_S216);

    thread df64_0 _S218 = _S206;

    thread df64_0 _S219 = _S217;

    df64_0 _S220 = x2A_1(&_S218, &_S219);
    return _S220;
}


df64_0 dsqrt_0(const df64_0 thread* a_10)
{

    df64_0 _S221 = x24init_0(0.0);

    thread df64_0 _S222 = _S221;

    bool _S223 = x3E_0(a_10, &_S222);

    df64_0 _S224;

    if(_S223)
    {

        df64_0 _S225 = invSqrt_0(a_10);

        thread df64_0 _S226 = _S225;

        df64_0 _S227 = x2A_1(a_10, &_S226);

        _S224 = _S227;

    }
    else
    {

        _S224 = _S221;

    }

    return _S224;
}


void rotate_0(array<df64_0, int(16)> thread* a_11, array<df64_0, int(16)> thread* v_3, uint p_4, uint q_1)
{
    uint _S228 = p_4 * 4U;

    df64_0 apq_0 = (*a_11)[_S228 + q_1];
    df64_0 _S229 = x24init_0(0.0);

    thread df64_0 _S230 = (*a_11)[_S228 + q_1];

    thread df64_0 _S231 = _S229;

    bool _S232 = x3Dx3D_0(&_S230, &_S231);

    if(_S232)
    {

        return;
    }

    thread df64_0 _S233 = apq_0;

    df64_0 _S234 = dabs_0(&_S233);



    df64_0 _S235 = x24init_0(9.99999968265522539e-21);

    thread df64_0 _S236 = (*a_11)[_S228 + p_4];

    df64_0 _S237 = dabs_0(&_S236);

    uint _S238 = q_1 * 4U;

    thread df64_0 _S239 = (*a_11)[_S238 + q_1];

    df64_0 _S240 = dabs_0(&_S239);

    thread df64_0 _S241 = _S237;

    thread df64_0 _S242 = _S240;

    df64_0 _S243 = x2B_0(&_S241, &_S242);

    thread df64_0 _S244 = _S235;

    thread df64_0 _S245 = _S243;

    df64_0 _S246 = x2A_1(&_S244, &_S245);

    thread df64_0 _S247 = _S234;

    thread df64_0 _S248 = _S246;

    bool _S249 = x3Cx3D_1(&_S247, &_S248);

    if(_S249)
    {

        return;
    }

    thread df64_0 _S250 = (*a_11)[_S238 + q_1];

    thread df64_0 _S251 = (*a_11)[_S228 + p_4];

    df64_0 _S252 = x2D_0(&_S250, &_S251);

    thread df64_0 _S253 = x24init_0(2.0);

    thread df64_0 _S254 = apq_0;

    df64_0 _S255 = x2A_1(&_S253, &_S254);

    thread df64_0 _S256 = _S252;

    thread df64_0 _S257 = _S255;

    df64_0 _S258 = _1(&_S256, &_S257);

    thread df64_0 _S259 = _S258;

    df64_0 _S260 = dabs_0(&_S259);

    df64_0 _S261 = x24init_0(1.0e+10);

    thread df64_0 _S262 = _S260;

    thread df64_0 _S263 = _S261;

    bool _S264 = x3E_0(&_S262, &_S263);

    df64_0 t_3;



    if(_S264)
    {

        thread df64_0 _S265 = x24init_0(0.5);

        thread df64_0 _S266 = _S258;

        df64_0 _S267 = _1(&_S265, &_S266);

        t_3 = _S267;

    }
    else
    {

        thread df64_0 _S268 = _S258;

        thread df64_0 _S269 = _S229;

        bool _S270 = x3C_0(&_S268, &_S269);

        float _S271;
        if(_S270)
        {

            _S271 = -1.0;

        }
        else
        {

            _S271 = 1.0;

        }

        df64_0 _S272 = x24init_0(_S271);

        thread df64_0 _S273 = _S258;

        thread df64_0 _S274 = _S258;

        df64_0 _S275 = x2A_1(&_S273, &_S274);

        df64_0 _S276 = x24init_0(1.0);

        thread df64_0 _S277 = _S275;

        thread df64_0 _S278 = _S276;

        df64_0 _S279 = x2B_0(&_S277, &_S278);

        thread df64_0 _S280 = _S279;

        df64_0 _S281 = dsqrt_0(&_S280);

        thread df64_0 _S282 = _S260;

        thread df64_0 _S283 = _S281;

        df64_0 _S284 = x2B_0(&_S282, &_S283);

        thread df64_0 _S285 = _S272;

        thread df64_0 _S286 = _S284;

        df64_0 _S287 = _1(&_S285, &_S286);

        t_3 = _S287;

    }

    thread df64_0 _S288 = t_3;

    thread df64_0 _S289 = t_3;

    df64_0 _S290 = x2A_1(&_S288, &_S289);

    df64_0 _S291 = x24init_0(1.0);

    thread df64_0 _S292 = _S290;

    thread df64_0 _S293 = _S291;

    df64_0 _S294 = x2B_0(&_S292, &_S293);

    thread df64_0 _S295 = _S294;

    df64_0 _S296 = invSqrt_0(&_S295);

    thread df64_0 _S297 = t_3;

    thread df64_0 _S298 = _S296;

    df64_0 _S299 = x2A_1(&_S297, &_S298);

    df64_0 akp_0 = (*a_11)[p_4];

    df64_0 akq_0 = (*a_11)[q_1];

    thread df64_0 _S300 = _S296;

    thread df64_0 _S301 = (*a_11)[p_4];

    df64_0 _S302 = x2A_1(&_S300, &_S301);

    thread df64_0 _S303 = _S299;

    thread df64_0 _S304 = (*a_11)[q_1];

    df64_0 _S305 = x2A_1(&_S303, &_S304);

    thread df64_0 _S306 = _S302;

    thread df64_0 _S307 = _S305;

    df64_0 _S308 = x2D_0(&_S306, &_S307);
    (*a_11)[p_4] = _S308;

    thread df64_0 _S309 = _S299;

    thread df64_0 _S310 = akp_0;

    df64_0 _S311 = x2A_1(&_S309, &_S310);

    thread df64_0 _S312 = _S296;

    thread df64_0 _S313 = akq_0;

    df64_0 _S314 = x2A_1(&_S312, &_S313);

    thread df64_0 _S315 = _S311;

    thread df64_0 _S316 = _S314;

    df64_0 _S317 = x2B_0(&_S315, &_S316);
    (*a_11)[q_1] = _S317;
    df64_0 vkp_0 = (*v_3)[p_4];

    df64_0 vkq_0 = (*v_3)[q_1];

    thread df64_0 _S318 = _S296;

    thread df64_0 _S319 = (*v_3)[p_4];

    df64_0 _S320 = x2A_1(&_S318, &_S319);

    thread df64_0 _S321 = _S299;

    thread df64_0 _S322 = (*v_3)[q_1];

    df64_0 _S323 = x2A_1(&_S321, &_S322);

    thread df64_0 _S324 = _S320;

    thread df64_0 _S325 = _S323;

    df64_0 _S326 = x2D_0(&_S324, &_S325);
    (*v_3)[p_4] = _S326;

    thread df64_0 _S327 = _S299;

    thread df64_0 _S328 = vkp_0;

    df64_0 _S329 = x2A_1(&_S327, &_S328);

    thread df64_0 _S330 = _S296;

    thread df64_0 _S331 = vkq_0;

    df64_0 _S332 = x2A_1(&_S330, &_S331);

    thread df64_0 _S333 = _S329;

    thread df64_0 _S334 = _S332;

    df64_0 _S335 = x2B_0(&_S333, &_S334);
    (*v_3)[q_1] = _S335;

    uint _S336 = 4U + p_4;

    df64_0 akp_1 = (*a_11)[_S336];

    uint _S337 = 4U + q_1;

    df64_0 akq_1 = (*a_11)[_S337];

    thread df64_0 _S338 = _S296;

    thread df64_0 _S339 = (*a_11)[_S336];

    df64_0 _S340 = x2A_1(&_S338, &_S339);

    thread df64_0 _S341 = _S299;

    thread df64_0 _S342 = (*a_11)[_S337];

    df64_0 _S343 = x2A_1(&_S341, &_S342);

    thread df64_0 _S344 = _S340;

    thread df64_0 _S345 = _S343;

    df64_0 _S346 = x2D_0(&_S344, &_S345);
    (*a_11)[_S336] = _S346;

    thread df64_0 _S347 = _S299;

    thread df64_0 _S348 = akp_1;

    df64_0 _S349 = x2A_1(&_S347, &_S348);

    thread df64_0 _S350 = _S296;

    thread df64_0 _S351 = akq_1;

    df64_0 _S352 = x2A_1(&_S350, &_S351);

    thread df64_0 _S353 = _S349;

    thread df64_0 _S354 = _S352;

    df64_0 _S355 = x2B_0(&_S353, &_S354);
    (*a_11)[_S337] = _S355;
    df64_0 vkp_1 = (*v_3)[_S336];

    df64_0 vkq_1 = (*v_3)[_S337];

    thread df64_0 _S356 = _S296;

    thread df64_0 _S357 = (*v_3)[_S336];

    df64_0 _S358 = x2A_1(&_S356, &_S357);

    thread df64_0 _S359 = _S299;

    thread df64_0 _S360 = (*v_3)[_S337];

    df64_0 _S361 = x2A_1(&_S359, &_S360);

    thread df64_0 _S362 = _S358;

    thread df64_0 _S363 = _S361;

    df64_0 _S364 = x2D_0(&_S362, &_S363);
    (*v_3)[_S336] = _S364;

    thread df64_0 _S365 = _S299;

    thread df64_0 _S366 = vkp_1;

    df64_0 _S367 = x2A_1(&_S365, &_S366);

    thread df64_0 _S368 = _S296;

    thread df64_0 _S369 = vkq_1;

    df64_0 _S370 = x2A_1(&_S368, &_S369);

    thread df64_0 _S371 = _S367;

    thread df64_0 _S372 = _S370;

    df64_0 _S373 = x2B_0(&_S371, &_S372);
    (*v_3)[_S337] = _S373;

    uint _S374 = 8U + p_4;

    df64_0 akp_2 = (*a_11)[_S374];

    uint _S375 = 8U + q_1;

    df64_0 akq_2 = (*a_11)[_S375];

    thread df64_0 _S376 = _S296;

    thread df64_0 _S377 = (*a_11)[_S374];

    df64_0 _S378 = x2A_1(&_S376, &_S377);

    thread df64_0 _S379 = _S299;

    thread df64_0 _S380 = (*a_11)[_S375];

    df64_0 _S381 = x2A_1(&_S379, &_S380);

    thread df64_0 _S382 = _S378;

    thread df64_0 _S383 = _S381;

    df64_0 _S384 = x2D_0(&_S382, &_S383);
    (*a_11)[_S374] = _S384;

    thread df64_0 _S385 = _S299;

    thread df64_0 _S386 = akp_2;

    df64_0 _S387 = x2A_1(&_S385, &_S386);

    thread df64_0 _S388 = _S296;

    thread df64_0 _S389 = akq_2;

    df64_0 _S390 = x2A_1(&_S388, &_S389);

    thread df64_0 _S391 = _S387;

    thread df64_0 _S392 = _S390;

    df64_0 _S393 = x2B_0(&_S391, &_S392);
    (*a_11)[_S375] = _S393;
    df64_0 vkp_2 = (*v_3)[_S374];

    df64_0 vkq_2 = (*v_3)[_S375];

    thread df64_0 _S394 = _S296;

    thread df64_0 _S395 = (*v_3)[_S374];

    df64_0 _S396 = x2A_1(&_S394, &_S395);

    thread df64_0 _S397 = _S299;

    thread df64_0 _S398 = (*v_3)[_S375];

    df64_0 _S399 = x2A_1(&_S397, &_S398);

    thread df64_0 _S400 = _S396;

    thread df64_0 _S401 = _S399;

    df64_0 _S402 = x2D_0(&_S400, &_S401);
    (*v_3)[_S374] = _S402;

    thread df64_0 _S403 = _S299;

    thread df64_0 _S404 = vkp_2;

    df64_0 _S405 = x2A_1(&_S403, &_S404);

    thread df64_0 _S406 = _S296;

    thread df64_0 _S407 = vkq_2;

    df64_0 _S408 = x2A_1(&_S406, &_S407);

    thread df64_0 _S409 = _S405;

    thread df64_0 _S410 = _S408;

    df64_0 _S411 = x2B_0(&_S409, &_S410);
    (*v_3)[_S375] = _S411;

    uint _S412 = 12U + p_4;

    df64_0 akp_3 = (*a_11)[_S412];

    uint _S413 = 12U + q_1;

    df64_0 akq_3 = (*a_11)[_S413];

    thread df64_0 _S414 = _S296;

    thread df64_0 _S415 = (*a_11)[_S412];

    df64_0 _S416 = x2A_1(&_S414, &_S415);

    thread df64_0 _S417 = _S299;

    thread df64_0 _S418 = (*a_11)[_S413];

    df64_0 _S419 = x2A_1(&_S417, &_S418);

    thread df64_0 _S420 = _S416;

    thread df64_0 _S421 = _S419;

    df64_0 _S422 = x2D_0(&_S420, &_S421);
    (*a_11)[_S412] = _S422;

    thread df64_0 _S423 = _S299;

    thread df64_0 _S424 = akp_3;

    df64_0 _S425 = x2A_1(&_S423, &_S424);

    thread df64_0 _S426 = _S296;

    thread df64_0 _S427 = akq_3;

    df64_0 _S428 = x2A_1(&_S426, &_S427);

    thread df64_0 _S429 = _S425;

    thread df64_0 _S430 = _S428;

    df64_0 _S431 = x2B_0(&_S429, &_S430);
    (*a_11)[_S413] = _S431;
    df64_0 vkp_3 = (*v_3)[_S412];

    df64_0 vkq_3 = (*v_3)[_S413];

    thread df64_0 _S432 = _S296;

    thread df64_0 _S433 = (*v_3)[_S412];

    df64_0 _S434 = x2A_1(&_S432, &_S433);

    thread df64_0 _S435 = _S299;

    thread df64_0 _S436 = (*v_3)[_S413];

    df64_0 _S437 = x2A_1(&_S435, &_S436);

    thread df64_0 _S438 = _S434;

    thread df64_0 _S439 = _S437;

    df64_0 _S440 = x2D_0(&_S438, &_S439);
    (*v_3)[_S412] = _S440;

    thread df64_0 _S441 = _S299;

    thread df64_0 _S442 = vkp_3;

    df64_0 _S443 = x2A_1(&_S441, &_S442);

    thread df64_0 _S444 = _S296;

    thread df64_0 _S445 = vkq_3;

    df64_0 _S446 = x2A_1(&_S444, &_S445);

    thread df64_0 _S447 = _S443;

    thread df64_0 _S448 = _S446;

    df64_0 _S449 = x2B_0(&_S447, &_S448);
    (*v_3)[_S413] = _S449;

    df64_0 apk_0 = (*a_11)[_S228];

    df64_0 aqk_0 = (*a_11)[_S238];

    thread df64_0 _S450 = _S296;

    thread df64_0 _S451 = (*a_11)[_S228];

    df64_0 _S452 = x2A_1(&_S450, &_S451);

    thread df64_0 _S453 = _S299;

    thread df64_0 _S454 = (*a_11)[_S238];

    df64_0 _S455 = x2A_1(&_S453, &_S454);

    thread df64_0 _S456 = _S452;

    thread df64_0 _S457 = _S455;

    df64_0 _S458 = x2D_0(&_S456, &_S457);
    (*a_11)[_S228] = _S458;

    thread df64_0 _S459 = _S299;

    thread df64_0 _S460 = apk_0;

    df64_0 _S461 = x2A_1(&_S459, &_S460);

    thread df64_0 _S462 = _S296;

    thread df64_0 _S463 = aqk_0;

    df64_0 _S464 = x2A_1(&_S462, &_S463);

    thread df64_0 _S465 = _S461;

    thread df64_0 _S466 = _S464;

    df64_0 _S467 = x2B_0(&_S465, &_S466);
    (*a_11)[_S238] = _S467;

    df64_0 apk_1 = (*a_11)[_S228 + 1U];

    df64_0 aqk_1 = (*a_11)[_S238 + 1U];

    thread df64_0 _S468 = _S296;

    thread df64_0 _S469 = (*a_11)[_S228 + 1U];

    df64_0 _S470 = x2A_1(&_S468, &_S469);

    thread df64_0 _S471 = _S299;

    thread df64_0 _S472 = (*a_11)[_S238 + 1U];

    df64_0 _S473 = x2A_1(&_S471, &_S472);

    thread df64_0 _S474 = _S470;

    thread df64_0 _S475 = _S473;

    df64_0 _S476 = x2D_0(&_S474, &_S475);
    (*a_11)[_S228 + 1U] = _S476;

    thread df64_0 _S477 = _S299;

    thread df64_0 _S478 = apk_1;

    df64_0 _S479 = x2A_1(&_S477, &_S478);

    thread df64_0 _S480 = _S296;

    thread df64_0 _S481 = aqk_1;

    df64_0 _S482 = x2A_1(&_S480, &_S481);

    thread df64_0 _S483 = _S479;

    thread df64_0 _S484 = _S482;

    df64_0 _S485 = x2B_0(&_S483, &_S484);
    (*a_11)[_S238 + 1U] = _S485;

    df64_0 apk_2 = (*a_11)[_S228 + 2U];

    df64_0 aqk_2 = (*a_11)[_S238 + 2U];

    thread df64_0 _S486 = _S296;

    thread df64_0 _S487 = (*a_11)[_S228 + 2U];

    df64_0 _S488 = x2A_1(&_S486, &_S487);

    thread df64_0 _S489 = _S299;

    thread df64_0 _S490 = (*a_11)[_S238 + 2U];

    df64_0 _S491 = x2A_1(&_S489, &_S490);

    thread df64_0 _S492 = _S488;

    thread df64_0 _S493 = _S491;

    df64_0 _S494 = x2D_0(&_S492, &_S493);
    (*a_11)[_S228 + 2U] = _S494;

    thread df64_0 _S495 = _S299;

    thread df64_0 _S496 = apk_2;

    df64_0 _S497 = x2A_1(&_S495, &_S496);

    thread df64_0 _S498 = _S296;

    thread df64_0 _S499 = aqk_2;

    df64_0 _S500 = x2A_1(&_S498, &_S499);

    thread df64_0 _S501 = _S497;

    thread df64_0 _S502 = _S500;

    df64_0 _S503 = x2B_0(&_S501, &_S502);
    (*a_11)[_S238 + 2U] = _S503;

    df64_0 apk_3 = (*a_11)[_S228 + 3U];

    df64_0 aqk_3 = (*a_11)[_S238 + 3U];

    thread df64_0 _S504 = _S296;

    thread df64_0 _S505 = (*a_11)[_S228 + 3U];

    df64_0 _S506 = x2A_1(&_S504, &_S505);

    thread df64_0 _S507 = _S299;

    thread df64_0 _S508 = (*a_11)[_S238 + 3U];

    df64_0 _S509 = x2A_1(&_S507, &_S508);

    thread df64_0 _S510 = _S506;

    thread df64_0 _S511 = _S509;

    df64_0 _S512 = x2D_0(&_S510, &_S511);
    (*a_11)[_S228 + 3U] = _S512;

    thread df64_0 _S513 = _S299;

    thread df64_0 _S514 = apk_3;

    df64_0 _S515 = x2A_1(&_S513, &_S514);

    thread df64_0 _S516 = _S296;

    thread df64_0 _S517 = aqk_3;

    df64_0 _S518 = x2A_1(&_S516, &_S517);

    thread df64_0 _S519 = _S515;

    thread df64_0 _S520 = _S518;

    df64_0 _S521 = x2B_0(&_S519, &_S520);
    (*a_11)[_S238 + 3U] = _S521;

    return;
}


bool x21x3D_0(const df64_0 thread* x_39, const df64_0 thread* y_34)
{

    bool _S522 = df64_eq_0(x_39, y_34);

    return !_S522;
}


bool x21x3D_1(const df64_0 thread* x_40, const df64_0 thread* y_35)
{

    bool _S523 = df64_eq_0(x_40, y_35);

    return !_S523;
}


df64_3_0 _3(const df64_3_0 thread* a_12, const df64_0 thread* s_6)
{

    df64_0 _S524 = _1(&a_12->x_17, s_6);

    df64_0 _S525 = _1(&a_12->y_14, s_6);

    df64_0 _S526 = _1(&a_12->z_0, s_6);

    thread df64_0 _S527 = _S524;

    thread df64_0 _S528 = _S525;

    thread df64_0 _S529 = _S526;

    df64_3_0 _S530 = df64_3_x24init_0(&_S527, &_S528, &_S529);

    return _S530;
}


df64_3_0 smallestEigenvector_0(const array<df64_0, int(10)> thread* m_1, bool thread* ok_0)
{

    df64_0 _S531 = (*m_1)[symIndex_0(0U, 0U)];

    bool _S532 = dfinite_0(&(*m_1)[symIndex_0(0U, 0U)]);

    thread array<df64_0, int(16)> a_13;

    a_13[0U] = _S531;

    thread array<df64_0, int(16)> v_4;

    df64_0 _S533 = x24init_0(1.0);

    v_4[0U] = _S533;

    df64_0 _S534 = (*m_1)[symIndex_0(0U, 1U)];

    bool finite_0;

    if(_S532)
    {

        bool _S535 = dfinite_0(&(*m_1)[symIndex_0(0U, 1U)]);

        finite_0 = _S535;

    }
    else
    {

        finite_0 = false;

    }
    a_13[1U] = _S534;
    df64_0 _S536 = x24init_0(0.0);

    v_4[1U] = _S536;

    df64_0 _S537 = (*m_1)[symIndex_0(0U, 2U)];

    if(finite_0)
    {

        bool _S538 = dfinite_0(&(*m_1)[symIndex_0(0U, 2U)]);

        finite_0 = _S538;

    }
    else
    {

        finite_0 = false;

    }
    a_13[2U] = _S537;
    v_4[2U] = _S536;

    df64_0 _S539 = (*m_1)[symIndex_0(0U, 3U)];

    if(finite_0)
    {

        bool _S540 = dfinite_0(&(*m_1)[symIndex_0(0U, 3U)]);

        finite_0 = _S540;

    }
    else
    {

        finite_0 = false;

    }
    a_13[3U] = _S539;
    v_4[3U] = _S536;

    df64_0 _S541 = (*m_1)[symIndex_0(1U, 0U)];

    if(finite_0)
    {

        bool _S542 = dfinite_0(&(*m_1)[symIndex_0(1U, 0U)]);

        finite_0 = _S542;

    }
    else
    {

        finite_0 = false;

    }
    a_13[4U] = _S541;
    v_4[4U] = _S536;

    df64_0 _S543 = (*m_1)[symIndex_0(1U, 1U)];

    if(finite_0)
    {

        bool _S544 = dfinite_0(&(*m_1)[symIndex_0(1U, 1U)]);

        finite_0 = _S544;

    }
    else
    {

        finite_0 = false;

    }
    a_13[5U] = _S543;
    v_4[5U] = _S533;

    df64_0 _S545 = (*m_1)[symIndex_0(1U, 2U)];

    if(finite_0)
    {

        bool _S546 = dfinite_0(&(*m_1)[symIndex_0(1U, 2U)]);

        finite_0 = _S546;

    }
    else
    {

        finite_0 = false;

    }
    a_13[6U] = _S545;
    v_4[6U] = _S536;

    df64_0 _S547 = (*m_1)[symIndex_0(1U, 3U)];

    if(finite_0)
    {

        bool _S548 = dfinite_0(&(*m_1)[symIndex_0(1U, 3U)]);

        finite_0 = _S548;

    }
    else
    {

        finite_0 = false;

    }
    a_13[7U] = _S547;
    v_4[7U] = _S536;

    df64_0 _S549 = (*m_1)[symIndex_0(2U, 0U)];

    if(finite_0)
    {

        bool _S550 = dfinite_0(&(*m_1)[symIndex_0(2U, 0U)]);

        finite_0 = _S550;

    }
    else
    {

        finite_0 = false;

    }
    a_13[8U] = _S549;
    v_4[8U] = _S536;

    df64_0 _S551 = (*m_1)[symIndex_0(2U, 1U)];

    if(finite_0)
    {

        bool _S552 = dfinite_0(&(*m_1)[symIndex_0(2U, 1U)]);

        finite_0 = _S552;

    }
    else
    {

        finite_0 = false;

    }
    a_13[9U] = _S551;
    v_4[9U] = _S536;

    df64_0 _S553 = (*m_1)[symIndex_0(2U, 2U)];

    if(finite_0)
    {

        bool _S554 = dfinite_0(&(*m_1)[symIndex_0(2U, 2U)]);

        finite_0 = _S554;

    }
    else
    {

        finite_0 = false;

    }
    a_13[10U] = _S553;
    v_4[10U] = _S533;

    df64_0 _S555 = (*m_1)[symIndex_0(2U, 3U)];

    if(finite_0)
    {

        bool _S556 = dfinite_0(&(*m_1)[symIndex_0(2U, 3U)]);

        finite_0 = _S556;

    }
    else
    {

        finite_0 = false;

    }
    a_13[11U] = _S555;
    v_4[11U] = _S536;

    df64_0 _S557 = (*m_1)[symIndex_0(3U, 0U)];

    if(finite_0)
    {

        bool _S558 = dfinite_0(&(*m_1)[symIndex_0(3U, 0U)]);

        finite_0 = _S558;

    }
    else
    {

        finite_0 = false;

    }
    a_13[12U] = _S557;
    v_4[12U] = _S536;

    df64_0 _S559 = (*m_1)[symIndex_0(3U, 1U)];

    if(finite_0)
    {

        bool _S560 = dfinite_0(&(*m_1)[symIndex_0(3U, 1U)]);

        finite_0 = _S560;

    }
    else
    {

        finite_0 = false;

    }
    a_13[13U] = _S559;
    v_4[13U] = _S536;

    df64_0 _S561 = (*m_1)[symIndex_0(3U, 2U)];

    if(finite_0)
    {

        bool _S562 = dfinite_0(&(*m_1)[symIndex_0(3U, 2U)]);

        finite_0 = _S562;

    }
    else
    {

        finite_0 = false;

    }
    a_13[14U] = _S561;
    v_4[14U] = _S536;

    df64_0 _S563 = (*m_1)[symIndex_0(3U, 3U)];

    if(finite_0)
    {

        bool _S564 = dfinite_0(&(*m_1)[symIndex_0(3U, 3U)]);

        finite_0 = _S564;

    }
    else
    {

        finite_0 = false;

    }
    a_13[15U] = _S563;
    v_4[15U] = _S533;


    *ok_0 = false;
    if(!finite_0)
    {

        thread df64_0 _S565 = _S536;

        thread df64_0 _S566 = _S536;

        thread df64_0 _S567 = _S536;

        df64_3_0 _S568 = df64_3_x24init_0(&_S565, &_S566, &_S567);
        return _S568;
    }

    uint sweep_0 = 0U;
    for(;;)
    {

        if(sweep_0 < 12U)
        {
        }
        else
        {

            break;
        }
        thread df64_0 off_0 = _S536;

        thread df64_0 total_0 = _S536;

        thread df64_0 _S569 = a_13[0U];

        thread df64_0 _S570 = a_13[0U];

        df64_0 _S571 = x2A_1(&_S569, &_S570);

        thread df64_0 _S572 = _S571;

        x2Bx3D_0(&total_0, &_S572);

        thread df64_0 _S573 = a_13[1U];

        thread df64_0 _S574 = a_13[1U];

        df64_0 _S575 = x2A_1(&_S573, &_S574);

        thread df64_0 _S576 = _S575;

        x2Bx3D_0(&total_0, &_S576);

        thread df64_0 _S577 = _S575;

        x2Bx3D_0(&off_0, &_S577);

        thread df64_0 _S578 = a_13[2U];

        thread df64_0 _S579 = a_13[2U];

        df64_0 _S580 = x2A_1(&_S578, &_S579);

        thread df64_0 _S581 = _S580;

        x2Bx3D_0(&total_0, &_S581);

        thread df64_0 _S582 = _S580;

        x2Bx3D_0(&off_0, &_S582);

        thread df64_0 _S583 = a_13[3U];

        thread df64_0 _S584 = a_13[3U];

        df64_0 _S585 = x2A_1(&_S583, &_S584);

        thread df64_0 _S586 = _S585;

        x2Bx3D_0(&total_0, &_S586);

        thread df64_0 _S587 = _S585;

        x2Bx3D_0(&off_0, &_S587);

        thread df64_0 _S588 = a_13[4U];

        thread df64_0 _S589 = a_13[4U];

        df64_0 _S590 = x2A_1(&_S588, &_S589);

        thread df64_0 _S591 = _S590;

        x2Bx3D_0(&total_0, &_S591);

        thread df64_0 _S592 = _S590;

        x2Bx3D_0(&off_0, &_S592);

        thread df64_0 _S593 = a_13[5U];

        thread df64_0 _S594 = a_13[5U];

        df64_0 _S595 = x2A_1(&_S593, &_S594);

        thread df64_0 _S596 = _S595;

        x2Bx3D_0(&total_0, &_S596);

        thread df64_0 _S597 = a_13[6U];

        thread df64_0 _S598 = a_13[6U];

        df64_0 _S599 = x2A_1(&_S597, &_S598);

        thread df64_0 _S600 = _S599;

        x2Bx3D_0(&total_0, &_S600);

        thread df64_0 _S601 = _S599;

        x2Bx3D_0(&off_0, &_S601);

        thread df64_0 _S602 = a_13[7U];

        thread df64_0 _S603 = a_13[7U];

        df64_0 _S604 = x2A_1(&_S602, &_S603);

        thread df64_0 _S605 = _S604;

        x2Bx3D_0(&total_0, &_S605);

        thread df64_0 _S606 = _S604;

        x2Bx3D_0(&off_0, &_S606);

        thread df64_0 _S607 = a_13[8U];

        thread df64_0 _S608 = a_13[8U];

        df64_0 _S609 = x2A_1(&_S607, &_S608);

        thread df64_0 _S610 = _S609;

        x2Bx3D_0(&total_0, &_S610);

        thread df64_0 _S611 = _S609;

        x2Bx3D_0(&off_0, &_S611);

        thread df64_0 _S612 = a_13[9U];

        thread df64_0 _S613 = a_13[9U];

        df64_0 _S614 = x2A_1(&_S612, &_S613);

        thread df64_0 _S615 = _S614;

        x2Bx3D_0(&total_0, &_S615);

        thread df64_0 _S616 = _S614;

        x2Bx3D_0(&off_0, &_S616);

        thread df64_0 _S617 = a_13[10U];

        thread df64_0 _S618 = a_13[10U];

        df64_0 _S619 = x2A_1(&_S617, &_S618);

        thread df64_0 _S620 = _S619;

        x2Bx3D_0(&total_0, &_S620);

        thread df64_0 _S621 = a_13[11U];

        thread df64_0 _S622 = a_13[11U];

        df64_0 _S623 = x2A_1(&_S621, &_S622);

        thread df64_0 _S624 = _S623;

        x2Bx3D_0(&total_0, &_S624);

        thread df64_0 _S625 = _S623;

        x2Bx3D_0(&off_0, &_S625);

        thread df64_0 _S626 = a_13[12U];

        thread df64_0 _S627 = a_13[12U];

        df64_0 _S628 = x2A_1(&_S626, &_S627);

        thread df64_0 _S629 = _S628;

        x2Bx3D_0(&total_0, &_S629);

        thread df64_0 _S630 = _S628;

        x2Bx3D_0(&off_0, &_S630);

        thread df64_0 _S631 = a_13[13U];

        thread df64_0 _S632 = a_13[13U];

        df64_0 _S633 = x2A_1(&_S631, &_S632);

        thread df64_0 _S634 = _S633;

        x2Bx3D_0(&total_0, &_S634);

        thread df64_0 _S635 = _S633;

        x2Bx3D_0(&off_0, &_S635);

        thread df64_0 _S636 = a_13[14U];

        thread df64_0 _S637 = a_13[14U];

        df64_0 _S638 = x2A_1(&_S636, &_S637);

        thread df64_0 _S639 = _S638;

        x2Bx3D_0(&total_0, &_S639);

        thread df64_0 _S640 = _S638;

        x2Bx3D_0(&off_0, &_S640);

        thread df64_0 _S641 = a_13[15U];

        thread df64_0 _S642 = a_13[15U];

        df64_0 _S643 = x2A_1(&_S641, &_S642);

        thread df64_0 _S644 = _S643;

        x2Bx3D_0(&total_0, &_S644);

        thread df64_0 _S645 = x24init_0(1.00000000317107685e-30);

        thread df64_0 _S646 = total_0;

        df64_0 _S647 = x2A_1(&_S645, &_S646);

        thread df64_0 _S648 = off_0;

        thread df64_0 _S649 = _S647;

        bool _S650 = x3E_0(&_S648, &_S649);

        if(!_S650)
        {

            break;
        }

        rotate_0(&a_13, &v_4, 0U, 1U);

        rotate_0(&a_13, &v_4, 2U, 3U);
        rotate_0(&a_13, &v_4, 0U, 2U);

        rotate_0(&a_13, &v_4, 1U, 3U);
        rotate_0(&a_13, &v_4, 0U, 3U);

        rotate_0(&a_13, &v_4, 1U, 2U);

        sweep_0 = sweep_0 + 1U;

    }

    df64_0 _S651 = a_13[int(0)];

    thread df64_0 _S652 = a_13[5U];

    thread df64_0 _S653 = _S651;

    bool _S654 = x3C_0(&_S652, &_S653);

    uint k_0;

    df64_0 best_0;



    if(_S654)
    {

        best_0 = a_13[5U];

        k_0 = 1U;

    }
    else
    {

        best_0 = _S651;

        k_0 = 0U;

    }

    thread df64_0 _S655 = a_13[10U];

    thread df64_0 _S656 = best_0;

    bool _S657 = x3C_0(&_S655, &_S656);

    if(_S657)
    {

        best_0 = a_13[10U];

        k_0 = 2U;

    }

    thread df64_0 _S658 = a_13[15U];

    thread df64_0 _S659 = best_0;

    bool _S660 = x3C_0(&_S658, &_S659);

    if(_S660)
    {

        k_0 = 3U;

    }

    df64_0 w_3 = v_4[12U + k_0];

    thread df64_0 _S661 = v_4[12U + k_0];

    thread df64_0 _S662 = _S536;

    bool _S663 = x21x3D_0(&_S661, &_S662);
    *ok_0 = _S663;

    df64_3_0 _S664;
    if(_S663)
    {

        thread df64_0 _S665 = v_4[k_0];

        thread df64_0 _S666 = v_4[4U + k_0];

        thread df64_0 _S667 = v_4[8U + k_0];

        df64_3_0 _S668 = df64_3_x24init_0(&_S665, &_S666, &_S667);

        thread df64_3_0 _S669 = _S668;

        thread df64_0 _S670 = w_3;

        df64_3_0 _S671 = _3(&_S669, &_S670);

        _S664 = _S671;

    }
    else
    {

        thread df64_0 _S672 = _S536;

        thread df64_0 _S673 = _S536;

        thread df64_0 _S674 = _S536;

        df64_3_0 _S675 = df64_3_x24init_0(&_S672, &_S673, &_S674);

        _S664 = _S675;

    }

    return _S664;
}


df64_3_0 triangulateTwo_0(const Pose64_0 thread* p1_0, const Pose64_0 thread* p2_0, const df64_3_0 thread* ray1_0, const df64_3_0 thread* ray2_0, bool thread* ok_1)
{

    df64_2_0 _S676 = df64_3_xy_get_0(ray1_0);

    thread df64_2_0 _S677 = _S676;

    df64_2_0 _S678 = _2(&_S677, &ray1_0->z_0);

    df64_2_0 _S679 = df64_3_xy_get_0(ray2_0);

    thread df64_2_0 _S680 = _S679;

    df64_2_0 _S681 = _2(&_S680, &ray2_0->z_0);


    thread array<df64_0, int(10)> m_2;


    df64_0 _S682 = x24init_0(0.0);

    m_2[0U] = _S682;

    m_2[1U] = _S682;

    m_2[2U] = _S682;

    m_2[3U] = _S682;

    m_2[4U] = _S682;

    m_2[5U] = _S682;

    m_2[6U] = _S682;

    m_2[7U] = _S682;

    m_2[8U] = _S682;

    m_2[9U] = _S682;

    df64_4_0 _S683 = df64_4_x24init_0(&p1_0->r2_0, &(&p1_0->t_2)->z_0);

    thread df64_0 _S684 = _S678.x_19;

    thread df64_4_0 _S685 = _S683;

    df64_4_0 _S686 = x2A_3(&_S684, &_S685);

    df64_4_0 _S687 = df64_4_x24init_0(&p1_0->r0_0, &(&p1_0->t_2)->x_17);

    thread df64_4_0 _S688 = _S686;

    thread df64_4_0 _S689 = _S687;

    df64_4_0 _S690 = x2D_1(&_S688, &_S689);

    thread df64_4_0 _S691 = _S690;

    addOuter_0(&m_2, &_S691);

    thread df64_0 _S692 = _S678.y_16;

    thread df64_4_0 _S693 = _S683;

    df64_4_0 _S694 = x2A_3(&_S692, &_S693);

    df64_4_0 _S695 = df64_4_x24init_0(&p1_0->r1_0, &(&p1_0->t_2)->y_14);

    thread df64_4_0 _S696 = _S694;

    thread df64_4_0 _S697 = _S695;

    df64_4_0 _S698 = x2D_1(&_S696, &_S697);

    thread df64_4_0 _S699 = _S698;

    addOuter_0(&m_2, &_S699);

    df64_4_0 _S700 = df64_4_x24init_0(&p2_0->r2_0, &(&p2_0->t_2)->z_0);

    thread df64_0 _S701 = _S681.x_19;

    thread df64_4_0 _S702 = _S700;

    df64_4_0 _S703 = x2A_3(&_S701, &_S702);

    df64_4_0 _S704 = df64_4_x24init_0(&p2_0->r0_0, &(&p2_0->t_2)->x_17);

    thread df64_4_0 _S705 = _S703;

    thread df64_4_0 _S706 = _S704;

    df64_4_0 _S707 = x2D_1(&_S705, &_S706);

    thread df64_4_0 _S708 = _S707;

    addOuter_0(&m_2, &_S708);

    thread df64_0 _S709 = _S681.y_16;

    thread df64_4_0 _S710 = _S700;

    df64_4_0 _S711 = x2A_3(&_S709, &_S710);

    df64_4_0 _S712 = df64_4_x24init_0(&p2_0->r1_0, &(&p2_0->t_2)->y_14);

    thread df64_4_0 _S713 = _S711;

    thread df64_4_0 _S714 = _S712;

    df64_4_0 _S715 = x2D_1(&_S713, &_S714);

    thread df64_4_0 _S716 = _S715;

    addOuter_0(&m_2, &_S716);

    thread array<df64_0, int(10)> _S717 = m_2;

    df64_3_0 _S718 = smallestEigenvector_0(&_S717, ok_1);

    return _S718;
}


df64_0 dot3_0(const df64_3_0 thread* a_14, const df64_3_0 thread* b_7)
{

    df64_0 _S719 = x2A_1(&a_14->x_17, &b_7->x_17);

    df64_0 _S720 = x2A_1(&a_14->y_14, &b_7->y_14);

    thread df64_0 _S721 = _S719;

    thread df64_0 _S722 = _S720;

    df64_0 _S723 = x2B_0(&_S721, &_S722);

    df64_0 _S724 = x2A_1(&a_14->z_0, &b_7->z_0);

    thread df64_0 _S725 = _S723;

    thread df64_0 _S726 = _S724;

    df64_0 _S727 = x2B_0(&_S725, &_S726);

    return _S727;
}


bool df64_ge_0(const df64_0 thread* x_41, const df64_0 thread* y_36)
{

    float _S728 = x_41->hi_0;

    float _S729 = y_36->hi_0;

    bool _S730;

    if((x_41->hi_0) > (y_36->hi_0))
    {

        _S730 = true;

    }
    else
    {

        if(_S728 == _S729)
        {

            _S730 = (x_41->lo_0) >= (y_36->lo_0);

        }
        else
        {

            _S730 = false;

        }

    }

    return _S730;
}


bool x3Ex3D_0(const df64_0 thread* x_42, const df64_0 thread* y_37)
{

    bool _S731 = df64_ge_0(x_42, y_37);

    return _S731;
}


bool positiveDepth_0(const Pose64_0 thread* p_5, const df64_3_0 thread* x_43)
{

    df64_0 _S732 = dot3_0(&p_5->r2_0, x_43);

    thread df64_0 _S733 = _S732;

    df64_0 _S734 = x2B_0(&_S733, &(&p_5->t_2)->z_0);

    df64_0 _S735 = x24init_0(2.22044604925031308e-16);

    thread df64_0 _S736 = _S734;

    thread df64_0 _S737 = _S735;

    bool _S738 = x3Ex3D_0(&_S736, &_S737);

    return _S738;
}


df64_3_0 x2A_4(const df64_3_0 thread* a_15, const df64_0 thread* s_7)
{

    df64_0 _S739 = x2A_1(&a_15->x_17, s_7);

    df64_0 _S740 = x2A_1(&a_15->y_14, s_7);

    df64_0 _S741 = x2A_1(&a_15->z_0, s_7);

    thread df64_0 _S742 = _S739;

    thread df64_0 _S743 = _S740;

    thread df64_0 _S744 = _S741;

    df64_3_0 _S745 = df64_3_x24init_0(&_S742, &_S743, &_S744);

    return _S745;
}


df64_3_0 x2B_1(const df64_3_0 thread* a_16, const df64_3_0 thread* b_8)
{

    df64_0 _S746 = x2B_0(&a_16->x_17, &b_8->x_17);

    df64_0 _S747 = x2B_0(&a_16->y_14, &b_8->y_14);

    df64_0 _S748 = x2B_0(&a_16->z_0, &b_8->z_0);

    thread df64_0 _S749 = _S746;

    thread df64_0 _S750 = _S747;

    thread df64_0 _S751 = _S748;

    df64_3_0 _S752 = df64_3_x24init_0(&_S749, &_S750, &_S751);

    return _S752;
}


df64_3_0 x2D_3(const df64_3_0 thread* a_17)
{

    df64_0 _S753 = x2D_2(&a_17->x_17);

    df64_0 _S754 = x2D_2(&a_17->y_14);

    df64_0 _S755 = x2D_2(&a_17->z_0);

    thread df64_0 _S756 = _S753;

    thread df64_0 _S757 = _S754;

    thread df64_0 _S758 = _S755;

    df64_3_0 _S759 = df64_3_x24init_0(&_S756, &_S757, &_S758);

    return _S759;
}


df64_3_0 centreOf_0(const Pose64_0 thread* p_6)
{

    df64_3_0 _S760 = x2A_4(&p_6->r0_0, &(&p_6->t_2)->x_17);

    df64_3_0 _S761 = x2A_4(&p_6->r1_0, &(&p_6->t_2)->y_14);

    thread df64_3_0 _S762 = _S760;

    thread df64_3_0 _S763 = _S761;

    df64_3_0 _S764 = x2B_1(&_S762, &_S763);

    df64_3_0 _S765 = x2A_4(&p_6->r2_0, &(&p_6->t_2)->z_0);

    thread df64_3_0 _S766 = _S764;

    thread df64_3_0 _S767 = _S765;

    df64_3_0 _S768 = x2B_1(&_S766, &_S767);

    thread df64_3_0 _S769 = _S768;

    df64_3_0 _S770 = x2D_3(&_S769);

    return _S770;
}


df64_3_0 x2D_4(const df64_3_0 thread* a_18, const df64_3_0 thread* b_9)
{

    df64_0 _S771 = x2D_0(&a_18->x_17, &b_9->x_17);

    df64_0 _S772 = x2D_0(&a_18->y_14, &b_9->y_14);

    df64_0 _S773 = x2D_0(&a_18->z_0, &b_9->z_0);

    thread df64_0 _S774 = _S771;

    thread df64_0 _S775 = _S772;

    thread df64_0 _S776 = _S773;

    df64_3_0 _S777 = df64_3_x24init_0(&_S774, &_S775, &_S776);

    return _S777;
}


bool angleOk_0(const df64_3_0 thread* c1_0, const df64_3_0 thread* c2_0, const df64_3_0 thread* x_44, const df64_0 constant* cos2_min_0)
{

    df64_3_0 _S778 = x2D_4(x_44, c1_0);

    df64_3_0 _S779 = x2D_4(x_44, c2_0);

    thread df64_3_0 _S780 = _S778;

    thread df64_3_0 _S781 = _S779;

    df64_0 _S782 = dot3_0(&_S780, &_S781);

    thread df64_3_0 _S783 = _S778;

    thread df64_3_0 _S784 = _S778;

    df64_0 _S785 = dot3_0(&_S783, &_S784);

    thread df64_3_0 _S786 = _S779;

    thread df64_3_0 _S787 = _S779;

    df64_0 _S788 = dot3_0(&_S786, &_S787);

    thread df64_0 _S789 = _S785;

    thread df64_0 _S790 = _S788;

    df64_0 _S791 = x2A_1(&_S789, &_S790);

    df64_0 _S792 = x24init_0(0.0);

    thread df64_0 _S793 = _S791;

    thread df64_0 _S794 = _S792;

    bool _S795 = x3E_0(&_S793, &_S794);

    bool _S796;

    if(_S795)
    {

        thread df64_0 _S797 = _S782;

        thread df64_0 _S798 = _S782;

        df64_0 _S799 = x2A_1(&_S797, &_S798);

        thread df64_0 _S800 = _S791;

        df64_0 _S801 = x2A_2(cos2_min_0, &_S800);

        thread df64_0 _S802 = _S799;

        thread df64_0 _S803 = _S801;

        bool _S804 = x3Cx3D_1(&_S802, &_S803);

        _S796 = _S804;

    }
    else
    {

        _S796 = false;

    }

    return _S796;
}


df64_3_0 toCamera_0(const Pose64_0 thread* p_7, const df64_3_0 thread* x_45)
{

    df64_0 _S805 = dot3_0(&p_7->r0_0, x_45);

    df64_0 _S806 = dot3_0(&p_7->r1_0, x_45);

    df64_0 _S807 = dot3_0(&p_7->r2_0, x_45);

    thread df64_0 _S808 = _S805;

    thread df64_0 _S809 = _S806;

    thread df64_0 _S810 = _S807;

    df64_3_0 _S811 = df64_3_x24init_0(&_S808, &_S809, &_S810);

    thread df64_3_0 _S812 = _S811;

    df64_3_0 _S813 = x2B_1(&_S812, &p_7->t_2);

    return _S813;
}


df64_3_0 cross3_0(const df64_3_0 thread* a_19, const df64_3_0 thread* b_10)
{

    df64_0 _S814 = x2A_1(&a_19->y_14, &b_10->z_0);

    df64_0 _S815 = x2A_1(&a_19->z_0, &b_10->y_14);

    thread df64_0 _S816 = _S814;

    thread df64_0 _S817 = _S815;

    df64_0 _S818 = x2D_0(&_S816, &_S817);

    df64_0 _S819 = x2A_1(&a_19->z_0, &b_10->x_17);

    df64_0 _S820 = x2A_1(&a_19->x_17, &b_10->z_0);

    thread df64_0 _S821 = _S819;

    thread df64_0 _S822 = _S820;

    df64_0 _S823 = x2D_0(&_S821, &_S822);

    df64_0 _S824 = x2A_1(&a_19->x_17, &b_10->y_14);

    df64_0 _S825 = x2A_1(&a_19->y_14, &b_10->x_17);

    thread df64_0 _S826 = _S824;

    thread df64_0 _S827 = _S825;

    df64_0 _S828 = x2D_0(&_S826, &_S827);

    thread df64_0 _S829 = _S818;

    thread df64_0 _S830 = _S823;

    thread df64_0 _S831 = _S828;

    df64_3_0 _S832 = df64_3_x24init_0(&_S829, &_S830, &_S831);

    return _S832;
}


df64_0 x24init_4(int h_5)
{

    thread df64_0 _S833;

    bool _S834 = h_5 < int(0);

    int _S835;

    if(_S834)
    {

        _S835 = - h_5;

    }
    else
    {

        _S835 = h_5;

    }
    _S833 = x24init_1(uint(_S835));
    if(_S834)
    {

        (&_S833)->hi_0 = - (&_S833)->hi_0;

        (&_S833)->lo_0 = - (&_S833)->lo_0;

    }

    return _S833;
}


df64_0 atanSmall_0(const df64_0 thread* t_4)
{

    df64_0 _S836 = x2A_1(t_4, t_4);

    df64_0 sum_0 = x24init_0(0.0);

    int k_1 = int(14);



    for(;;)
    {

        if(k_1 >= int(0))
        {
        }
        else
        {

            break;
        }
        df64_0 _S837 = x24init_4(int(2) * k_1 + int(1));

        thread df64_0 _S838 = x24init_4(int(1));

        thread df64_0 _S839 = _S837;

        df64_0 _S840 = _1(&_S838, &_S839);
        if((k_1 & int(1)) != int(0))
        {

            thread df64_0 _S841 = sum_0;

            thread df64_0 _S842 = _S836;

            df64_0 _S843 = x2A_1(&_S841, &_S842);

            thread df64_0 _S844 = _S843;

            thread df64_0 _S845 = _S840;

            df64_0 _S846 = x2D_0(&_S844, &_S845);

            sum_0 = _S846;

        }
        else
        {

            thread df64_0 _S847 = sum_0;

            thread df64_0 _S848 = _S836;

            df64_0 _S849 = x2A_1(&_S847, &_S848);

            thread df64_0 _S850 = _S849;

            thread df64_0 _S851 = _S840;

            df64_0 _S852 = x2B_0(&_S850, &_S851);

            sum_0 = _S852;

        }

        k_1 = k_1 - int(1);

    }

    thread df64_0 _S853 = sum_0;

    df64_0 _S854 = x2A_1(t_4, &_S853);

    return _S854;
}


df64_0 angularSq_0(const df64_3_0 thread* ray_0, const df64_3_0 thread* x_46)
{

    df64_0 _S855 = dot3_0(ray_0, x_46);

    df64_3_0 _S856 = cross3_0(ray_0, x_46);

    thread df64_3_0 _S857 = _S856;

    thread df64_3_0 _S858 = _S856;

    df64_0 _S859 = dot3_0(&_S857, &_S858);

    thread df64_0 _S860 = _S859;

    df64_0 _S861 = dsqrt_0(&_S860);

    df64_0 _S862 = x24init_0(0.0);

    thread df64_0 _S863 = _S855;

    thread df64_0 _S864 = _S862;

    bool _S865 = x3E_0(&_S863, &_S864);

    bool _S866;

    if(!_S865)
    {

        _S866 = true;

    }
    else
    {

        thread df64_0 _S867 = x24init_0(0.25);

        thread df64_0 _S868 = _S855;

        df64_0 _S869 = x2A_1(&_S867, &_S868);

        thread df64_0 _S870 = _S861;

        thread df64_0 _S871 = _S869;

        bool _S872 = x3E_0(&_S870, &_S871);

        _S866 = _S872;

    }

    if(_S866)
    {

        return x24init_0(1.00000001504746622e+30);
    }

    thread df64_0 _S873 = _S861;

    thread df64_0 _S874 = _S855;

    df64_0 _S875 = _1(&_S873, &_S874);

    thread df64_0 _S876 = _S875;

    df64_0 _S877 = atanSmall_0(&_S876);

    thread df64_0 _S878 = _S877;

    thread df64_0 _S879 = _S877;

    df64_0 _S880 = x2A_1(&_S878, &_S879);

    return _S880;
}


bool better_0(uint c1_1, const df64_0 thread* e1_0, uint h1_0, uint c2_1, const df64_0 thread* e2_0, uint h2_0)
{
    if(c1_1 != c2_1)
    {

        return c1_1 > c2_1;
    }

    bool _S881 = x21x3D_1(e1_0, e2_0);
    if(_S881)
    {

        bool _S882 = x3C_1(e1_0, e2_0);

        return _S882;
    }

    return h1_0 < h2_0;
}


float df64_hi_0(const df64_0 thread* v_5)
{

    return v_5->hi_0;
}


float df64_lo_0(const df64_0 thread* v_6)
{

    return v_6->lo_0;
}


df64_0 df64_join_0(float hi_3, float lo_3)
{

    return df64_make_0(hi_3, lo_3);
}


struct EntryPointParams_0
{
    df64_0 max_sq_0;
    df64_0 cos2_min_1;
    uint seed_2;
    uint stream_2;
    uint groups_x_0;
    uint num_sets_0;
};


struct KernelContext_0
{
    EntryPointParams_0 constant* entryPointParams_0;
    uint device* entryPointParams_set_ptr_0;
    uint device* entryPointParams_members_0;
    df64_0 device* entryPointParams_poses_0;
    df64_0 device* entryPointParams_rays_0;
    uint device* entryPointParams_kp_image_0;
    df64_0 device* entryPointParams_set_point_0;
    uint device* entryPointParams_set_success_0;
    uint device* entryPointParams_inlier_0;
    uint device* entryPointParams_local_inlier_0;
    array<uint, int(32)> threadgroup* gs_count_0;
    array<float, int(32)> threadgroup* gs_error_hi_0;
    array<float, int(32)> threadgroup* gs_error_lo_0;
    array<uint, int(32)> threadgroup* gs_index_0;
    array<array<float, int(10)>, int(32)> threadgroup* gs_matrix_hi_0;
    array<array<float, int(10)>, int(32)> threadgroup* gs_matrix_lo_0;
};


void groupBest_0(uint lid_0, uint thread* count_0, df64_0 thread* error_0, uint thread* index_0, KernelContext_0 thread* kernelContext_0)
{
    (*kernelContext_0->gs_count_0)[lid_0] = *count_0;

    df64_0 _S883 = *error_0;

    thread df64_0 _S884 = *error_0;

    float _S885 = df64_hi_0(&_S884);

    (*kernelContext_0->gs_error_hi_0)[lid_0] = _S885;

    thread df64_0 _S886 = _S883;

    float _S887 = df64_lo_0(&_S886);

    (*kernelContext_0->gs_error_lo_0)[lid_0] = _S887;

    (*kernelContext_0->gs_index_0)[lid_0] = *index_0;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint i_2 = 0U;
    for(;;)
    {

        if(i_2 < 32U)
        {
        }
        else
        {

            break;
        }
        uint h_6 = (*kernelContext_0->gs_index_0)[i_2];

        bool _S888;
        if(((*kernelContext_0->gs_index_0)[i_2]) != 4294967295U)
        {

            if((*index_0) == 4294967295U)
            {

                _S888 = true;

            }
            else
            {

                uint _S889 = (*kernelContext_0->gs_count_0)[i_2];

                thread df64_0 _S890 = df64_join_0((*kernelContext_0->gs_error_hi_0)[i_2], (*kernelContext_0->gs_error_lo_0)[i_2]);

                thread df64_0 _S891 = *error_0;

                bool _S892 = better_0(_S889, &_S890, h_6, *count_0, &_S891, *index_0);

                _S888 = _S892;

            }

        }
        else
        {

            _S888 = false;

        }

        if(_S888)
        {
            *count_0 = (*kernelContext_0->gs_count_0)[i_2];
            *error_0 = df64_join_0((*kernelContext_0->gs_error_hi_0)[i_2], (*kernelContext_0->gs_error_lo_0)[i_2]);
            *index_0 = h_6;

        }

        i_2 = i_2 + 1U;

    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    return;
}


df64_4_0 x2B_2(const df64_4_0 thread* a_20, const df64_4_0 thread* b_11)
{

    df64_0 _S893 = x2B_0(&a_20->x_21, &b_11->x_21);

    df64_0 _S894 = x2B_0(&a_20->y_18, &b_11->y_18);

    df64_0 _S895 = x2B_0(&a_20->z_2, &b_11->z_2);

    df64_0 _S896 = x2B_0(&a_20->w_0, &b_11->w_0);

    thread df64_0 _S897 = _S893;

    thread df64_0 _S898 = _S894;

    thread df64_0 _S899 = _S895;

    thread df64_0 _S900 = _S896;

    df64_4_0 _S901 = df64_4_x24init_1(&_S897, &_S898, &_S899, &_S900);

    return _S901;
}


void addMultiView_0(array<df64_0, int(10)> thread* m_3, const Pose64_0 thread* p_8, const df64_3_0 thread* r_1)
{

    df64_4_0 _S902 = df64_4_x24init_0(&p_8->r0_0, &(&p_8->t_2)->x_17);

    df64_4_0 _S903 = df64_4_x24init_0(&p_8->r1_0, &(&p_8->t_2)->y_14);

    df64_4_0 _S904 = df64_4_x24init_0(&p_8->r2_0, &(&p_8->t_2)->z_0);

    thread df64_4_0 _S905 = _S902;

    df64_4_0 _S906 = x2A_3(&r_1->x_17, &_S905);

    thread df64_4_0 _S907 = _S903;

    df64_4_0 _S908 = x2A_3(&r_1->y_14, &_S907);

    thread df64_4_0 _S909 = _S906;

    thread df64_4_0 _S910 = _S908;

    df64_4_0 _S911 = x2B_2(&_S909, &_S910);

    thread df64_4_0 _S912 = _S904;

    df64_4_0 _S913 = x2A_3(&r_1->z_0, &_S912);

    thread df64_4_0 _S914 = _S911;

    thread df64_4_0 _S915 = _S913;

    df64_4_0 _S916 = x2B_2(&_S914, &_S915);

    thread df64_4_0 _S917 = _S916;

    df64_4_0 _S918 = x2A_3(&r_1->x_17, &_S917);

    thread df64_4_0 _S919 = _S902;

    thread df64_4_0 _S920 = _S918;

    df64_4_0 _S921 = x2D_1(&_S919, &_S920);

    thread df64_4_0 _S922 = _S921;

    addOuter_0(m_3, &_S922);

    thread df64_4_0 _S923 = _S916;

    df64_4_0 _S924 = x2A_3(&r_1->y_14, &_S923);

    thread df64_4_0 _S925 = _S903;

    thread df64_4_0 _S926 = _S924;

    df64_4_0 _S927 = x2D_1(&_S925, &_S926);

    thread df64_4_0 _S928 = _S927;

    addOuter_0(m_3, &_S928);

    thread df64_4_0 _S929 = _S916;

    df64_4_0 _S930 = x2A_3(&r_1->z_0, &_S929);

    thread df64_4_0 _S931 = _S904;

    thread df64_4_0 _S932 = _S930;

    df64_4_0 _S933 = x2D_1(&_S931, &_S932);

    thread df64_4_0 _S934 = _S933;

    addOuter_0(m_3, &_S934);

    return;
}


void groupSum_0(uint lid_1, uint thread* count_1, df64_0 thread* error_1, KernelContext_0 thread* kernelContext_1)
{
    (*kernelContext_1->gs_count_0)[lid_1] = *count_1;

    df64_0 _S935 = *error_1;

    thread df64_0 _S936 = *error_1;

    float _S937 = df64_hi_0(&_S936);

    (*kernelContext_1->gs_error_hi_0)[lid_1] = _S937;

    thread df64_0 _S938 = _S935;

    float _S939 = df64_lo_0(&_S938);

    (*kernelContext_1->gs_error_lo_0)[lid_1] = _S939;

    threadgroup_barrier(mem_flags::mem_threadgroup);
    *count_1 = 0U;
    *error_1 = x24init_0(0.0);

    uint i_3 = 0U;
    for(;;)
    {

        if(i_3 < 32U)
        {
        }
        else
        {

            break;
        }
        *count_1 = *count_1 + (*kernelContext_1->gs_count_0)[i_3];

        thread df64_0 _S940 = df64_join_0((*kernelContext_1->gs_error_hi_0)[i_3], (*kernelContext_1->gs_error_lo_0)[i_3]);

        x2Bx3D_0(error_1, &_S940);

        i_3 = i_3 + 1U;

    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    return;
}


bool strictlyBetter_0(uint c1_2, const df64_0 thread* e1_1, uint c2_2, const df64_0 thread* e2_1)
{

    bool _S941;

    if(c1_2 > c2_2)
    {

        _S941 = true;

    }
    else
    {

        if(c1_2 == c2_2)
        {

            bool _S942 = x3C_1(e1_1, e2_1);

            _S941 = _S942;

        }
        else
        {

            _S941 = false;

        }

    }

    return _S941;
}


[[kernel]] void estimateSets(uint3 sv_groupthreadid_0 [[thread_position_in_threadgroup]], uint3 gid_0 [[threadgroup_position_in_grid]], EntryPointParams_0 constant* entryPointParams_1 [[buffer(0)]], uint device* entryPointParams_set_ptr_1 [[buffer(1)]], uint device* entryPointParams_members_1 [[buffer(2)]], df64_0 device* entryPointParams_poses_1 [[buffer(3)]], df64_0 device* entryPointParams_rays_1 [[buffer(4)]], uint device* entryPointParams_kp_image_1 [[buffer(5)]], df64_0 device* entryPointParams_set_point_1 [[buffer(6)]], uint device* entryPointParams_set_success_1 [[buffer(7)]], uint device* entryPointParams_inlier_1 [[buffer(8)]], uint device* entryPointParams_local_inlier_1 [[buffer(9)]])
{

    uint count_2;

    uint m_4;

    bool active_0;

    bool _S943;

    bool _S944;

    bool _S945;

    uint j_2;

    bool _S946;

    uint m_5;

    thread KernelContext_0 kernelContext_2;

    (&kernelContext_2)->entryPointParams_0 = entryPointParams_1;

    (&kernelContext_2)->entryPointParams_set_ptr_0 = entryPointParams_set_ptr_1;

    (&kernelContext_2)->entryPointParams_members_0 = entryPointParams_members_1;

    (&kernelContext_2)->entryPointParams_poses_0 = entryPointParams_poses_1;

    (&kernelContext_2)->entryPointParams_rays_0 = entryPointParams_rays_1;

    (&kernelContext_2)->entryPointParams_kp_image_0 = entryPointParams_kp_image_1;

    (&kernelContext_2)->entryPointParams_set_point_0 = entryPointParams_set_point_1;

    (&kernelContext_2)->entryPointParams_set_success_0 = entryPointParams_set_success_1;

    (&kernelContext_2)->entryPointParams_inlier_0 = entryPointParams_inlier_1;

    (&kernelContext_2)->entryPointParams_local_inlier_0 = entryPointParams_local_inlier_1;

    threadgroup array<uint, int(32)> gs_count_1;

    (&kernelContext_2)->gs_count_0 = &gs_count_1;

    threadgroup array<float, int(32)> gs_error_hi_1;

    (&kernelContext_2)->gs_error_hi_0 = &gs_error_hi_1;

    threadgroup array<float, int(32)> gs_error_lo_1;

    (&kernelContext_2)->gs_error_lo_0 = &gs_error_lo_1;

    threadgroup array<uint, int(32)> gs_index_1;

    (&kernelContext_2)->gs_index_0 = &gs_index_1;

    threadgroup array<array<float, int(10)>, int(32)> gs_matrix_hi_1;

    (&kernelContext_2)->gs_matrix_hi_0 = &gs_matrix_hi_1;

    threadgroup array<array<float, int(10)>, int(32)> gs_matrix_lo_1;

    (&kernelContext_2)->gs_matrix_lo_0 = &gs_matrix_lo_1;

    uint sv_groupindex_0 = (sv_groupthreadid_0[int(2)] + sv_groupthreadid_0[int(1)]) * 32U + sv_groupthreadid_0[int(0)];

    uint s_8 = gid_0.y * entryPointParams_1->groups_x_0 + gid_0.x;
    if(s_8 >= (entryPointParams_1->num_sets_0))
    {

        return;
    }

    uint start_0 = (&kernelContext_2)->entryPointParams_set_ptr_0[s_8];
    uint n_1 = (&kernelContext_2)->entryPointParams_set_ptr_0[s_8 + 1U] - start_0;

    uint m_6;
    if(n_1 < 2U)
    {

        m_6 = sv_groupindex_0;

        for(;;)
        {

            if(m_6 < n_1)
            {
            }
            else
            {

                break;
            }

            *((&kernelContext_2)->entryPointParams_inlier_0+(start_0 + m_6)) = 0U;

            m_6 = m_6 + 32U;

        }

        if(sv_groupindex_0 == 0U)
        {

            *((&kernelContext_2)->entryPointParams_set_success_0+s_8) = 0U;

        }

        return;
    }


    if(n_1 <= 15U)
    {

        m_6 = n_1 * (n_1 - 1U) / 2U;

    }
    else
    {

        m_6 = 256U;

    }
    thread uint best_count_0 = 0U;

    thread uint best_h_0 = 4294967295U;
    df64_0 _S947 = x24init_0(0.0);

    thread df64_0 best_error_0 = _S947;

    uint h_7 = sv_groupindex_0;
    for(;;)
    {

        if(h_7 < m_6)
        {
        }
        else
        {

            break;
        }
        uint2 ij_0 = hypothesisPair_0(h_7, n_1, (&kernelContext_2)->entryPointParams_0->seed_2, (&kernelContext_2)->entryPointParams_0->stream_2, s_8);
        uint k1_0 = (&kernelContext_2)->entryPointParams_members_0[start_0 + ij_0.x];

        uint k2_0 = (&kernelContext_2)->entryPointParams_members_0[start_0 + ij_0.y];
        Pose64_0 p1_1 = loadPose64_0((&kernelContext_2)->entryPointParams_poses_0, (&kernelContext_2)->entryPointParams_kp_image_0[k1_0]);

        Pose64_0 p2_1 = loadPose64_0((&kernelContext_2)->entryPointParams_poses_0, (&kernelContext_2)->entryPointParams_kp_image_0[k2_0]);

        df64_3_0 _S948 = loadD3_0((&kernelContext_2)->entryPointParams_rays_0, k1_0);

        df64_3_0 _S949 = loadD3_0((&kernelContext_2)->entryPointParams_rays_0, k2_0);

        thread Pose64_0 _S950 = p1_1;

        thread Pose64_0 _S951 = p2_1;

        thread df64_3_0 _S952 = _S948;

        thread df64_3_0 _S953 = _S949;

        thread bool ok_2;

        df64_3_0 _S954 = triangulateTwo_0(&_S950, &_S951, &_S952, &_S953, &ok_2);

        if(!ok_2)
        {

            active_0 = true;

        }
        else
        {

            thread Pose64_0 _S955 = p1_1;

            thread df64_3_0 _S956 = _S954;

            bool _S957 = positiveDepth_0(&_S955, &_S956);

            active_0 = !_S957;

        }

        if(active_0)
        {

            _S943 = true;

        }
        else
        {

            thread Pose64_0 _S958 = p2_1;

            thread df64_3_0 _S959 = _S954;

            bool _S960 = positiveDepth_0(&_S958, &_S959);

            _S943 = !_S960;

        }
        if(_S943)
        {

            _S944 = true;

        }
        else
        {

            thread Pose64_0 _S961 = p1_1;

            df64_3_0 _S962 = centreOf_0(&_S961);

            thread Pose64_0 _S963 = p2_1;

            df64_3_0 _S964 = centreOf_0(&_S963);

            thread df64_3_0 _S965 = _S962;

            thread df64_3_0 _S966 = _S964;

            thread df64_3_0 _S967 = _S954;

            bool _S968 = angleOk_0(&_S965, &_S966, &_S967, &(&kernelContext_2)->entryPointParams_0->cos2_min_1);

            _S944 = !_S968;

        }

        if(_S944)
        {
            h_7 = h_7 + 32U;

            continue;
        }

        thread df64_0 error_2 = _S947;

        m_4 = 0U;

        count_2 = 0U;
        for(;;)
        {

            if(m_4 < n_1)
            {
            }
            else
            {

                break;
            }
            uint k_2 = (&kernelContext_2)->entryPointParams_members_0[start_0 + m_4];
            df64_3_0 _S969 = loadD3_0((&kernelContext_2)->entryPointParams_rays_0, k_2);

            thread Pose64_0 _S970 = loadPose64_0((&kernelContext_2)->entryPointParams_poses_0, (&kernelContext_2)->entryPointParams_kp_image_0[k_2]);

            thread df64_3_0 _S971 = _S954;

            df64_3_0 _S972 = toCamera_0(&_S970, &_S971);

            thread df64_3_0 _S973 = _S969;

            thread df64_3_0 _S974 = _S972;

            df64_0 _S975 = angularSq_0(&_S973, &_S974);

            thread df64_0 _S976 = _S975;

            bool _S977 = x3Cx3D_0(&_S976, &(&kernelContext_2)->entryPointParams_0->max_sq_0);
            if(_S977)
            {
                uint _S978 = count_2 + 1U;

                thread df64_0 _S979 = _S975;

                x2Bx3D_0(&error_2, &_S979);

                count_2 = _S978;

            }

            m_4 = m_4 + 1U;

        }

        if(best_h_0 == 4294967295U)
        {

            _S945 = true;

        }
        else
        {

            thread df64_0 _S980 = error_2;

            thread df64_0 _S981 = best_error_0;

            bool _S982 = better_0(count_2, &_S980, h_7, best_count_0, &_S981, best_h_0);

            _S945 = _S982;

        }

        if(_S945)
        {
            best_count_0 = count_2;
            best_error_0 = error_2;
            best_h_0 = h_7;

        }

        h_7 = h_7 + 32U;

    }

    groupBest_0(sv_groupindex_0, &best_count_0, &best_error_0, &best_h_0, &kernelContext_2);

    if(best_h_0 == 4294967295U)
    {

        m_6 = sv_groupindex_0;

        for(;;)
        {

            if(m_6 < n_1)
            {
            }
            else
            {

                break;
            }

            *((&kernelContext_2)->entryPointParams_inlier_0+(start_0 + m_6)) = 0U;

            m_6 = m_6 + 32U;

        }

        if(sv_groupindex_0 == 0U)
        {

            *((&kernelContext_2)->entryPointParams_set_success_0+s_8) = 0U;

        }

        return;
    }


    uint2 ij_1 = hypothesisPair_0(best_h_0, n_1, (&kernelContext_2)->entryPointParams_0->seed_2, (&kernelContext_2)->entryPointParams_0->stream_2, s_8);
    uint k1_1 = (&kernelContext_2)->entryPointParams_members_0[start_0 + ij_1.x];

    uint k2_1 = (&kernelContext_2)->entryPointParams_members_0[start_0 + ij_1.y];

    Pose64_0 _S983 = loadPose64_0((&kernelContext_2)->entryPointParams_poses_0, (&kernelContext_2)->entryPointParams_kp_image_0[k2_1]);

    df64_3_0 _S984 = loadD3_0((&kernelContext_2)->entryPointParams_rays_0, k1_1);

    df64_3_0 _S985 = loadD3_0((&kernelContext_2)->entryPointParams_rays_0, k2_1);

    thread Pose64_0 _S986 = loadPose64_0((&kernelContext_2)->entryPointParams_poses_0, (&kernelContext_2)->entryPointParams_kp_image_0[k1_1]);

    thread Pose64_0 _S987 = _S983;

    thread df64_3_0 _S988 = _S984;

    thread df64_3_0 _S989 = _S985;

    thread bool ok_3;

    df64_3_0 _S990 = triangulateTwo_0(&_S986, &_S987, &_S988, &_S989, &ok_3);

    m_6 = sv_groupindex_0;


    for(;;)
    {

        if(m_6 < n_1)
        {
        }
        else
        {

            break;
        }
        uint _S991 = start_0 + m_6;

        uint k_3 = (&kernelContext_2)->entryPointParams_members_0[_S991];
        uint device* _S992 = (&kernelContext_2)->entryPointParams_inlier_0+_S991;

        df64_3_0 _S993 = loadD3_0((&kernelContext_2)->entryPointParams_rays_0, k_3);

        thread Pose64_0 _S994 = loadPose64_0((&kernelContext_2)->entryPointParams_poses_0, (&kernelContext_2)->entryPointParams_kp_image_0[k_3]);

        thread df64_3_0 _S995 = _S990;

        df64_3_0 _S996 = toCamera_0(&_S994, &_S995);

        thread df64_3_0 _S997 = _S993;

        thread df64_3_0 _S998 = _S996;

        df64_0 _S999 = angularSq_0(&_S997, &_S998);

        thread df64_0 _S1000 = _S999;

        bool _S1001 = x3Cx3D_0(&_S1000, &(&kernelContext_2)->entryPointParams_0->max_sq_0);

        if(_S1001)
        {

            h_7 = 1U;

        }
        else
        {

            h_7 = 0U;

        }

        *_S992 = h_7;

        m_6 = m_6 + 32U;

    }

    bool _S1002 = best_count_0 > 2U;

    count_2 = 0U;

    active_0 = _S1002;

    uint score_count_0 = best_count_0;

    df64_3_0 point_0 = _S990;

    df64_0 score_error_0 = best_error_0;
    for(;;)
    {

        if(count_2 < 10U)
        {

            _S943 = active_0;

        }
        else
        {

            _S943 = false;

        }

        if(_S943)
        {
        }
        else
        {

            break;
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup | mem_flags::mem_texture | mem_flags::mem_threadgroup_imageblock);
        thread array<df64_0, int(10)> part_0;


        part_0[0U] = _S947;

        part_0[1U] = _S947;

        part_0[2U] = _S947;

        part_0[3U] = _S947;

        part_0[4U] = _S947;

        part_0[5U] = _S947;

        part_0[6U] = _S947;

        part_0[7U] = _S947;

        part_0[8U] = _S947;

        part_0[9U] = _S947;

        m_6 = sv_groupindex_0;
        for(;;)
        {

            if(m_6 < n_1)
            {
            }
            else
            {

                break;
            }
            uint _S1003 = start_0 + m_6;

            if((*((&kernelContext_2)->entryPointParams_inlier_0+_S1003)) != 0U)
            {
                uint k_4 = (&kernelContext_2)->entryPointParams_members_0[_S1003];
                df64_3_0 _S1004 = loadD3_0((&kernelContext_2)->entryPointParams_rays_0, k_4);

                thread Pose64_0 _S1005 = loadPose64_0((&kernelContext_2)->entryPointParams_poses_0, (&kernelContext_2)->entryPointParams_kp_image_0[k_4]);

                thread df64_3_0 _S1006 = _S1004;

                addMultiView_0(&part_0, &_S1005, &_S1006);

            }

            m_6 = m_6 + 32U;

        }

        df64_0 _S1007 = part_0[0U];

        thread df64_0 _S1008 = part_0[0U];

        float _S1009 = df64_hi_0(&_S1008);

        (*(&kernelContext_2)->gs_matrix_hi_0)[sv_groupindex_0][0U] = _S1009;

        thread df64_0 _S1010 = _S1007;

        float _S1011 = df64_lo_0(&_S1010);

        (*(&kernelContext_2)->gs_matrix_lo_0)[sv_groupindex_0][0U] = _S1011;

        df64_0 _S1012 = part_0[1U];

        thread df64_0 _S1013 = part_0[1U];

        float _S1014 = df64_hi_0(&_S1013);

        (*(&kernelContext_2)->gs_matrix_hi_0)[sv_groupindex_0][1U] = _S1014;

        thread df64_0 _S1015 = _S1012;

        float _S1016 = df64_lo_0(&_S1015);

        (*(&kernelContext_2)->gs_matrix_lo_0)[sv_groupindex_0][1U] = _S1016;

        df64_0 _S1017 = part_0[2U];

        thread df64_0 _S1018 = part_0[2U];

        float _S1019 = df64_hi_0(&_S1018);

        (*(&kernelContext_2)->gs_matrix_hi_0)[sv_groupindex_0][2U] = _S1019;

        thread df64_0 _S1020 = _S1017;

        float _S1021 = df64_lo_0(&_S1020);

        (*(&kernelContext_2)->gs_matrix_lo_0)[sv_groupindex_0][2U] = _S1021;

        df64_0 _S1022 = part_0[3U];

        thread df64_0 _S1023 = part_0[3U];

        float _S1024 = df64_hi_0(&_S1023);

        (*(&kernelContext_2)->gs_matrix_hi_0)[sv_groupindex_0][3U] = _S1024;

        thread df64_0 _S1025 = _S1022;

        float _S1026 = df64_lo_0(&_S1025);

        (*(&kernelContext_2)->gs_matrix_lo_0)[sv_groupindex_0][3U] = _S1026;

        df64_0 _S1027 = part_0[4U];

        thread df64_0 _S1028 = part_0[4U];

        float _S1029 = df64_hi_0(&_S1028);

        (*(&kernelContext_2)->gs_matrix_hi_0)[sv_groupindex_0][4U] = _S1029;

        thread df64_0 _S1030 = _S1027;

        float _S1031 = df64_lo_0(&_S1030);

        (*(&kernelContext_2)->gs_matrix_lo_0)[sv_groupindex_0][4U] = _S1031;

        df64_0 _S1032 = part_0[5U];

        thread df64_0 _S1033 = part_0[5U];

        float _S1034 = df64_hi_0(&_S1033);

        (*(&kernelContext_2)->gs_matrix_hi_0)[sv_groupindex_0][5U] = _S1034;

        thread df64_0 _S1035 = _S1032;

        float _S1036 = df64_lo_0(&_S1035);

        (*(&kernelContext_2)->gs_matrix_lo_0)[sv_groupindex_0][5U] = _S1036;

        df64_0 _S1037 = part_0[6U];

        thread df64_0 _S1038 = part_0[6U];

        float _S1039 = df64_hi_0(&_S1038);

        (*(&kernelContext_2)->gs_matrix_hi_0)[sv_groupindex_0][6U] = _S1039;

        thread df64_0 _S1040 = _S1037;

        float _S1041 = df64_lo_0(&_S1040);

        (*(&kernelContext_2)->gs_matrix_lo_0)[sv_groupindex_0][6U] = _S1041;

        df64_0 _S1042 = part_0[7U];

        thread df64_0 _S1043 = part_0[7U];

        float _S1044 = df64_hi_0(&_S1043);

        (*(&kernelContext_2)->gs_matrix_hi_0)[sv_groupindex_0][7U] = _S1044;

        thread df64_0 _S1045 = _S1042;

        float _S1046 = df64_lo_0(&_S1045);

        (*(&kernelContext_2)->gs_matrix_lo_0)[sv_groupindex_0][7U] = _S1046;

        df64_0 _S1047 = part_0[8U];

        thread df64_0 _S1048 = part_0[8U];

        float _S1049 = df64_hi_0(&_S1048);

        (*(&kernelContext_2)->gs_matrix_hi_0)[sv_groupindex_0][8U] = _S1049;

        thread df64_0 _S1050 = _S1047;

        float _S1051 = df64_lo_0(&_S1050);

        (*(&kernelContext_2)->gs_matrix_lo_0)[sv_groupindex_0][8U] = _S1051;

        df64_0 _S1052 = part_0[9U];

        thread df64_0 _S1053 = part_0[9U];

        float _S1054 = df64_hi_0(&_S1053);

        (*(&kernelContext_2)->gs_matrix_hi_0)[sv_groupindex_0][9U] = _S1054;

        thread df64_0 _S1055 = _S1052;

        float _S1056 = df64_lo_0(&_S1055);

        (*(&kernelContext_2)->gs_matrix_lo_0)[sv_groupindex_0][9U] = _S1056;

        threadgroup_barrier(mem_flags::mem_threadgroup);
        thread array<df64_0, int(10)> matrix_0;

        for(;;)
        {

            for(;;)
            {
                for(;;)
                {
                    thread df64_0 sum_1 = _S947;

                    uint l_1 = 0U;
                    for(;;)
                    {

                        if(l_1 < 32U)
                        {
                        }
                        else
                        {

                            break;
                        }

                        thread df64_0 _S1057 = df64_join_0((*(&kernelContext_2)->gs_matrix_hi_0)[l_1][0U], (*(&kernelContext_2)->gs_matrix_lo_0)[l_1][0U]);

                        x2Bx3D_0(&sum_1, &_S1057);

                        l_1 = l_1 + 1U;

                    }

                    matrix_0[0U] = sum_1;

                    break;
                }

                break;
            }

            for(;;)
            {

                for(;;)
                {
                    thread df64_0 sum_2 = _S947;

                    uint l_2 = 0U;
                    for(;;)
                    {

                        if(l_2 < 32U)
                        {
                        }
                        else
                        {

                            break;
                        }

                        thread df64_0 _S1058 = df64_join_0((*(&kernelContext_2)->gs_matrix_hi_0)[l_2][1U], (*(&kernelContext_2)->gs_matrix_lo_0)[l_2][1U]);

                        x2Bx3D_0(&sum_2, &_S1058);

                        l_2 = l_2 + 1U;

                    }

                    matrix_0[1U] = sum_2;

                    break;
                }

                break;
            }

            for(;;)
            {

                for(;;)
                {
                    thread df64_0 sum_3 = _S947;

                    uint l_3 = 0U;
                    for(;;)
                    {

                        if(l_3 < 32U)
                        {
                        }
                        else
                        {

                            break;
                        }

                        thread df64_0 _S1059 = df64_join_0((*(&kernelContext_2)->gs_matrix_hi_0)[l_3][2U], (*(&kernelContext_2)->gs_matrix_lo_0)[l_3][2U]);

                        x2Bx3D_0(&sum_3, &_S1059);

                        l_3 = l_3 + 1U;

                    }

                    matrix_0[2U] = sum_3;

                    break;
                }

                break;
            }

            for(;;)
            {

                for(;;)
                {
                    thread df64_0 sum_4 = _S947;

                    uint l_4 = 0U;
                    for(;;)
                    {

                        if(l_4 < 32U)
                        {
                        }
                        else
                        {

                            break;
                        }

                        thread df64_0 _S1060 = df64_join_0((*(&kernelContext_2)->gs_matrix_hi_0)[l_4][3U], (*(&kernelContext_2)->gs_matrix_lo_0)[l_4][3U]);

                        x2Bx3D_0(&sum_4, &_S1060);

                        l_4 = l_4 + 1U;

                    }

                    matrix_0[3U] = sum_4;

                    break;
                }

                break;
            }

            for(;;)
            {

                for(;;)
                {
                    thread df64_0 sum_5 = _S947;

                    uint l_5 = 0U;
                    for(;;)
                    {

                        if(l_5 < 32U)
                        {
                        }
                        else
                        {

                            break;
                        }

                        thread df64_0 _S1061 = df64_join_0((*(&kernelContext_2)->gs_matrix_hi_0)[l_5][4U], (*(&kernelContext_2)->gs_matrix_lo_0)[l_5][4U]);

                        x2Bx3D_0(&sum_5, &_S1061);

                        l_5 = l_5 + 1U;

                    }

                    matrix_0[4U] = sum_5;

                    break;
                }

                break;
            }

            for(;;)
            {

                for(;;)
                {
                    thread df64_0 sum_6 = _S947;

                    uint l_6 = 0U;
                    for(;;)
                    {

                        if(l_6 < 32U)
                        {
                        }
                        else
                        {

                            break;
                        }

                        thread df64_0 _S1062 = df64_join_0((*(&kernelContext_2)->gs_matrix_hi_0)[l_6][5U], (*(&kernelContext_2)->gs_matrix_lo_0)[l_6][5U]);

                        x2Bx3D_0(&sum_6, &_S1062);

                        l_6 = l_6 + 1U;

                    }

                    matrix_0[5U] = sum_6;

                    break;
                }

                break;
            }

            for(;;)
            {

                for(;;)
                {
                    thread df64_0 sum_7 = _S947;

                    uint l_7 = 0U;
                    for(;;)
                    {

                        if(l_7 < 32U)
                        {
                        }
                        else
                        {

                            break;
                        }

                        thread df64_0 _S1063 = df64_join_0((*(&kernelContext_2)->gs_matrix_hi_0)[l_7][6U], (*(&kernelContext_2)->gs_matrix_lo_0)[l_7][6U]);

                        x2Bx3D_0(&sum_7, &_S1063);

                        l_7 = l_7 + 1U;

                    }

                    matrix_0[6U] = sum_7;

                    break;
                }

                break;
            }

            for(;;)
            {

                for(;;)
                {
                    thread df64_0 sum_8 = _S947;

                    uint l_8 = 0U;
                    for(;;)
                    {

                        if(l_8 < 32U)
                        {
                        }
                        else
                        {

                            break;
                        }

                        thread df64_0 _S1064 = df64_join_0((*(&kernelContext_2)->gs_matrix_hi_0)[l_8][7U], (*(&kernelContext_2)->gs_matrix_lo_0)[l_8][7U]);

                        x2Bx3D_0(&sum_8, &_S1064);

                        l_8 = l_8 + 1U;

                    }

                    matrix_0[7U] = sum_8;

                    break;
                }

                break;
            }

            for(;;)
            {

                for(;;)
                {
                    thread df64_0 sum_9 = _S947;

                    uint l_9 = 0U;
                    for(;;)
                    {

                        if(l_9 < 32U)
                        {
                        }
                        else
                        {

                            break;
                        }

                        thread df64_0 _S1065 = df64_join_0((*(&kernelContext_2)->gs_matrix_hi_0)[l_9][8U], (*(&kernelContext_2)->gs_matrix_lo_0)[l_9][8U]);

                        x2Bx3D_0(&sum_9, &_S1065);

                        l_9 = l_9 + 1U;

                    }

                    matrix_0[8U] = sum_9;

                    break;
                }

                break;
            }

            for(;;)
            {

                for(;;)
                {
                    thread df64_0 sum_10 = _S947;

                    uint l_10 = 0U;
                    for(;;)
                    {

                        if(l_10 < 32U)
                        {
                        }
                        else
                        {

                            break;
                        }

                        thread df64_0 _S1066 = df64_join_0((*(&kernelContext_2)->gs_matrix_hi_0)[l_10][9U], (*(&kernelContext_2)->gs_matrix_lo_0)[l_10][9U]);

                        x2Bx3D_0(&sum_10, &_S1066);

                        l_10 = l_10 + 1U;

                    }

                    matrix_0[9U] = sum_10;

                    break;
                }

                break;
            }

            break;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        thread array<df64_0, int(10)> _S1067 = matrix_0;
        thread bool ok_4;

        df64_3_0 _S1068 = smallestEigenvector_0(&_S1067, &ok_4);



        thread uint bad_0 = 0U;

        m_4 = sv_groupindex_0;
        for(;;)
        {

            if(m_4 < n_1)
            {
            }
            else
            {

                break;
            }
            uint _S1069 = start_0 + m_4;

            if((*((&kernelContext_2)->entryPointParams_inlier_0+_S1069)) != 0U)
            {

                thread Pose64_0 _S1070 = loadPose64_0((&kernelContext_2)->entryPointParams_poses_0, (&kernelContext_2)->entryPointParams_kp_image_0[(&kernelContext_2)->entryPointParams_members_0[_S1069]]);

                thread df64_3_0 _S1071 = _S1068;

                bool _S1072 = positiveDepth_0(&_S1070, &_S1071);

                _S944 = !_S1072;

            }
            else
            {

                _S944 = false;

            }

            if(_S944)
            {

                bad_0 = bad_0 + 1U;

            }

            m_4 = m_4 + 32U;

        }

        uint _S1073 = n_1 * (n_1 - 1U) / 2U;

        h_7 = sv_groupindex_0;

        uint wide_0 = 0U;

        for(;;)
        {

            if(h_7 < _S1073)
            {

                _S944 = wide_0 == 0U;

            }
            else
            {

                _S944 = false;

            }

            if(_S944)
            {
            }
            else
            {

                break;
            }

            j_2 = 1U;


            for(;;)
            {

                uint _S1074 = j_2 + 1U;

                if((_S1074 * j_2 / 2U) <= h_7)
                {
                }
                else
                {

                    break;
                }

                j_2 = _S1074;

            }


            uint _S1075 = start_0 + (h_7 - j_2 * (j_2 - 1U) / 2U);

            if((*((&kernelContext_2)->entryPointParams_inlier_0+_S1075)) != 0U)
            {

                _S945 = (*((&kernelContext_2)->entryPointParams_inlier_0+(start_0 + j_2))) != 0U;

            }
            else
            {

                _S945 = false;

            }
            if(_S945)
            {

                thread Pose64_0 _S1076 = loadPose64_0((&kernelContext_2)->entryPointParams_poses_0, (&kernelContext_2)->entryPointParams_kp_image_0[(&kernelContext_2)->entryPointParams_members_0[_S1075]]);

                df64_3_0 _S1077 = centreOf_0(&_S1076);

                thread Pose64_0 _S1078 = loadPose64_0((&kernelContext_2)->entryPointParams_poses_0, (&kernelContext_2)->entryPointParams_kp_image_0[(&kernelContext_2)->entryPointParams_members_0[start_0 + j_2]]);

                df64_3_0 _S1079 = centreOf_0(&_S1078);

                thread df64_3_0 _S1080 = _S1077;

                thread df64_3_0 _S1081 = _S1079;

                thread df64_3_0 _S1082 = _S1068;

                bool _S1083 = angleOk_0(&_S1080, &_S1081, &_S1082, &(&kernelContext_2)->entryPointParams_0->cos2_min_1);

                _S946 = _S1083;

            }
            else
            {

                _S946 = false;

            }

            if(_S946)
            {

                wide_0 = 1U;

            }

            h_7 = h_7 + 32U;

        }

        thread uint count_3 = 0U;
        thread df64_0 error_3 = _S947;

        j_2 = sv_groupindex_0;
        for(;;)
        {

            if(j_2 < n_1)
            {
            }
            else
            {

                break;
            }
            uint _S1084 = start_0 + j_2;

            uint k_5 = (&kernelContext_2)->entryPointParams_members_0[_S1084];
            df64_3_0 _S1085 = loadD3_0((&kernelContext_2)->entryPointParams_rays_0, k_5);

            thread Pose64_0 _S1086 = loadPose64_0((&kernelContext_2)->entryPointParams_poses_0, (&kernelContext_2)->entryPointParams_kp_image_0[k_5]);

            thread df64_3_0 _S1087 = _S1068;

            df64_3_0 _S1088 = toCamera_0(&_S1086, &_S1087);

            thread df64_3_0 _S1089 = _S1085;

            thread df64_3_0 _S1090 = _S1088;

            df64_0 _S1091 = angularSq_0(&_S1089, &_S1090);

            thread df64_0 _S1092 = _S1091;

            bool _S1093 = x3Cx3D_0(&_S1092, &(&kernelContext_2)->entryPointParams_0->max_sq_0);

            uint device* _S1094 = (&kernelContext_2)->entryPointParams_local_inlier_0+_S1084;

            if(_S1093)
            {

                m_5 = 1U;

            }
            else
            {

                m_5 = 0U;

            }

            *_S1094 = m_5;
            if(_S1093)
            {
                count_3 = count_3 + 1U;

                thread df64_0 _S1095 = _S1091;

                x2Bx3D_0(&error_3, &_S1095);

            }

            j_2 = j_2 + 32U;

        }

        groupSum_0(sv_groupindex_0, &count_3, &error_3, &kernelContext_2);

        thread df64_0 flags_error_0 = x24init_1(wide_0);

        groupSum_0(sv_groupindex_0, &bad_0, &flags_error_0, &kernelContext_2);

        if(ok_4)
        {

            _S945 = bad_0 == 0U;

        }
        else
        {

            _S945 = false;

        }

        if(_S945)
        {

            thread df64_0 _S1096 = flags_error_0;

            thread df64_0 _S1097 = _S947;

            bool _S1098 = x3E_0(&_S1096, &_S1097);

            _S946 = _S1098;

        }
        else
        {

            _S946 = false;

        }

        bool improved_0;

        if(_S946)
        {

            thread df64_0 _S1099 = error_3;

            thread df64_0 _S1100 = score_error_0;

            bool _S1101 = strictlyBetter_0(count_3, &_S1099, score_count_0, &_S1100);

            improved_0 = _S1101;

        }
        else
        {

            improved_0 = false;

        }
        if(improved_0)
        {

            m_5 = sv_groupindex_0;

            for(;;)
            {

                if(m_5 < n_1)
                {
                }
                else
                {

                    break;
                }

                uint _S1102 = start_0 + m_5;

                *((&kernelContext_2)->entryPointParams_inlier_0+_S1102) = *((&kernelContext_2)->entryPointParams_local_inlier_0+_S1102);

                m_5 = m_5 + 32U;

            }

            score_count_0 = count_3;

            score_error_0 = error_3;

            point_0 = _S1068;

        }

        if(improved_0)
        {

            active_0 = score_count_0 >= 2U;

        }
        else
        {

            active_0 = false;

        }

        count_2 = count_2 + 1U;

    }

    bool success_0 = score_count_0 >= 2U;
    if(!success_0)
    {

        m_6 = sv_groupindex_0;

        for(;;)
        {

            if(m_6 < n_1)
            {
            }
            else
            {

                break;
            }

            *((&kernelContext_2)->entryPointParams_inlier_0+(start_0 + m_6)) = 0U;

            m_6 = m_6 + 32U;

        }

    }

    if(sv_groupindex_0 == 0U)
    {
        uint device* _S1103 = (&kernelContext_2)->entryPointParams_set_success_0+s_8;

        if(success_0)
        {

            m_6 = 1U;

        }
        else
        {

            m_6 = 0U;

        }

        *_S1103 = m_6;
        uint _S1104 = 3U * s_8;

        *((&kernelContext_2)->entryPointParams_set_point_0+_S1104) = point_0.x_17;
        *((&kernelContext_2)->entryPointParams_set_point_0+(_S1104 + 1U)) = point_0.y_14;
        *((&kernelContext_2)->entryPointParams_set_point_0+(_S1104 + 2U)) = point_0.z_0;

    }

    return;
}

