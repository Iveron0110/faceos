package com.swu.ai.faceos.ui.theme

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp

/**
 * iOS 风格视觉规范：深色底 + 半透明毛玻璃卡片 + 圆角胶囊按钮 + 大号数字。
 * 只改外观层，所有数值仍是真实测量值（没有为了好看而编数字）。
 */
object Ios {
    // 半透明毛玻璃：Alpha 取 D9，既能透出预览又能压住背景文字，保证读数清晰
    val cardBg = Color(0xD91C1C1E)
    val cardBorder = Color(0x1FFFFFFF)
    val hairline = Color(0x1FFFFFFF)
    val label = Color(0xFF8E8E93)
    val labelDim = Color(0xFF636366)
    val text = Color(0xFFFFFFFF)
    val accent = Color(0xFF0A84FF)
    val success = Color(0xFF30D158)
    val warning = Color(0xFFFF9F0A)
    val danger = Color(0xFFFF453A)
    val fill = Color(0x24FFFFFF)
    val radius = 20.dp
}

@Composable
fun GlassCard(
    modifier: Modifier = Modifier,
    padding: Int = 14,
    scrollable: Boolean = false,
    content: @Composable ColumnScope.() -> Unit,
) {
    Column(
        modifier = modifier
            .clip(RoundedCornerShape(Ios.radius))
            .background(Ios.cardBg)
            .border(0.6.dp, Ios.cardBorder, RoundedCornerShape(Ios.radius))
            .then(if (scrollable) Modifier.verticalScroll(rememberScrollState()) else Modifier)
            .padding(padding.dp),
        content = content,
    )
}

/** 发丝分割线 */
@Composable
fun Divider(modifier: Modifier = Modifier) {
    Box(
        modifier = modifier
            .padding(vertical = 10.dp)
            .fillMaxWidth()
            .height(0.6.dp)
            .background(Ios.hairline)
    )
}

/** 胶囊按钮：filled=true 为实心主按钮，false 为半透明次要按钮 */
@Composable
fun PillButton(
    text: String,
    filled: Boolean,
    tint: Color = Ios.accent,
    modifier: Modifier = Modifier,
    onClick: () -> Unit,
) {
    Box(
        modifier = modifier
            .clip(CircleShape)
            .background(if (filled) tint else Ios.fill)
            .clickable(onClick = onClick)
            .padding(horizontal = 16.dp, vertical = 9.dp),
        contentAlignment = Alignment.Center,
    ) {
        Text(
            text = text,
            color = if (filled) Color.White else Ios.text,
            fontSize = 12.sp,
            fontWeight = FontWeight.Medium,
            maxLines = 1,
        )
    }
}

/** 数据小格：上面大数字，下面灰色说明，iOS 的"指标块"写法 */
@Composable
fun StatCell(label: String, value: String, unit: String = "", tint: Color = Ios.text, modifier: Modifier = Modifier) {
    Column(modifier = modifier) {
        Row(verticalAlignment = Alignment.Bottom) {
            Text(value, color = tint, fontSize = 16.sp, fontWeight = FontWeight.SemiBold, maxLines = 1)
            if (unit.isNotEmpty()) {
                Text(
                    unit,
                    color = Ios.label,
                    fontSize = 9.sp,
                    modifier = Modifier.padding(start = 2.dp, bottom = 2.dp),
                )
            }
        }
        Text(label, color = Ios.label, fontSize = 9.sp, maxLines = 1)
    }
}

/** 顶部小胶囊标签：模式、量化档等 */
@Composable
fun Chip(text: String, tint: Color = Ios.label, modifier: Modifier = Modifier) {
    Box(
        modifier = modifier
            .clip(CircleShape)
            .background(Ios.fill)
            .padding(horizontal = 9.dp, vertical = 4.dp),
    ) {
        Text(text, color = tint, fontSize = 9.sp, maxLines = 1)
    }
}
