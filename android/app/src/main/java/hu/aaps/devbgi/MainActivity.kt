package hu.aaps.devbgi

import android.app.DatePickerDialog
import android.content.Intent
import android.os.Bundle
import android.view.View
import android.webkit.WebView
import android.widget.Button
import android.widget.CheckBox
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ProgressBar
import android.widget.ScrollView
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.FileProvider
import com.chaquo.python.Python
import com.google.android.material.button.MaterialButtonToggleGroup
import org.json.JSONObject
import java.io.File
import java.text.SimpleDateFormat
import java.util.Calendar
import java.util.Locale
import java.util.concurrent.Executors

class MainActivity : AppCompatActivity() {

    private val executor = Executors.newSingleThreadExecutor()
    private var mainPngPath: String = ""
    private var iobPngPath: String = ""
    private var activeTabId: Int = R.id.btnTabMain

    private lateinit var etStartDate: EditText
    private lateinit var etEndDate: EditText
    private lateinit var etStartHour: EditText
    private lateinit var etEndHour: EditText
    private lateinit var cbExcludeTt: CheckBox
    private lateinit var layoutSettings: LinearLayout
    private lateinit var etNsUrl: EditText
    private lateinit var etApiToken: EditText
    private lateinit var btnRun: Button
    private lateinit var btnShare: Button
    private lateinit var progressBar: ProgressBar
    private lateinit var tvStatus: TextView
    private lateinit var webView: WebView
    private lateinit var scrollAdvice: ScrollView
    private lateinit var tvAdvice: TextView
    private lateinit var scrollLog: ScrollView
    private lateinit var tvLog: TextView

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        etStartDate = findViewById(R.id.etStartDate)
        etEndDate = findViewById(R.id.etEndDate)
        etStartHour = findViewById(R.id.etStartHour)
        etEndHour = findViewById(R.id.etEndHour)
        cbExcludeTt = findViewById(R.id.cbExcludeTt)
        layoutSettings = findViewById(R.id.layoutSettings)
        etNsUrl = findViewById(R.id.etNsUrl)
        etApiToken = findViewById(R.id.etApiToken)
        btnRun = findViewById(R.id.btnRun)
        btnShare = findViewById(R.id.btnShare)
        progressBar = findViewById(R.id.progressBar)
        tvStatus = findViewById(R.id.tvStatus)
        webView = findViewById(R.id.webView)
        scrollAdvice = findViewById(R.id.scrollAdvice)
        tvAdvice = findViewById(R.id.tvAdvice)
        scrollLog = findViewById(R.id.scrollLog)
        tvLog = findViewById(R.id.tvLog)

        webView.settings.apply {
            allowFileAccess = true
            builtInZoomControls = true
            displayZoomControls = false
            loadWithOverviewMode = true
            useWideViewPort = true
        }

        val prefs = getSharedPreferences("dev_bgi_prefs", MODE_PRIVATE)
        val today = SimpleDateFormat("yyyy.MM.dd", Locale.US).format(Calendar.getInstance().time)
        etStartDate.setText(prefs.getString("start_date", today))
        etEndDate.setText(prefs.getString("end_date", today))
        etStartHour.setText(prefs.getInt("start_hour", 0).toString())
        etEndHour.setText(prefs.getInt("end_hour", 11).toString())
        cbExcludeTt.isChecked = prefs.getBoolean("exclude_tt", false)
        etNsUrl.setText(prefs.getString("ns_url", ""))
        etApiToken.setText(prefs.getString("api_token", ""))

        etStartDate.setOnClickListener { pickDate(etStartDate) }
        etEndDate.setOnClickListener { pickDate(etEndDate) }

        findViewById<Button>(R.id.btnToggleSettings).setOnClickListener {
            layoutSettings.visibility =
                if (layoutSettings.visibility == View.VISIBLE) View.GONE else View.VISIBLE
        }

        findViewById<MaterialButtonToggleGroup>(R.id.tabGroup)
            .addOnButtonCheckedListener { _, checkedId, isChecked ->
                if (isChecked) {
                    activeTabId = checkedId
                    renderActiveTab()
                }
            }

        btnRun.setOnClickListener { startAnalysis() }
        btnShare.setOnClickListener { shareCurrentPng() }
    }

    private fun pickDate(target: EditText) {
        val cal = Calendar.getInstance()
        val parts = target.text.toString().split(".")
        if (parts.size == 3) {
            val y = parts[0].toIntOrNull()
            val m = parts[1].toIntOrNull()
            val d = parts[2].toIntOrNull()
            if (y != null && m != null && d != null) {
                cal.set(y, m - 1, d)
            }
        }
        DatePickerDialog(
            this,
            { _, year, month, day ->
                target.setText(String.format(Locale.US, "%04d.%02d.%02d", year, month + 1, day))
            },
            cal.get(Calendar.YEAR),
            cal.get(Calendar.MONTH),
            cal.get(Calendar.DAY_OF_MONTH)
        ).show()
    }

    private fun startAnalysis() {
        val startDate = etStartDate.text.toString().trim()
        val endDate = etEndDate.text.toString().trim()
        val startHour = etStartHour.text.toString().trim().toIntOrNull()
        val endHour = etEndHour.text.toString().trim().toIntOrNull()

        if (startHour == null || endHour == null || startHour !in 0..23 || endHour !in 1..24 || startHour >= endHour) {
            tvStatus.text = "Hibás óratartomány (0 ≤ START_HOUR < END_HOUR ≤ 24)."
            return
        }

        val excludeTt = cbExcludeTt.isChecked
        val nsUrl = etNsUrl.text.toString().trim()
        val apiToken = etApiToken.text.toString().trim()

        getSharedPreferences("dev_bgi_prefs", MODE_PRIVATE).edit()
            .putString("start_date", startDate)
            .putString("end_date", endDate)
            .putInt("start_hour", startHour)
            .putInt("end_hour", endHour)
            .putBoolean("exclude_tt", excludeTt)
            .putString("ns_url", nsUrl)
            .putString("api_token", apiToken)
            .apply()

        btnRun.isEnabled = false
        btnShare.isEnabled = false
        progressBar.visibility = View.VISIBLE
        tvStatus.text = "Adatok letöltése és elemzés folyamatban..."

        val outDir = File(filesDir, "devbgi_out").absolutePath

        executor.execute {
            val resultJson = try {
                val py = Python.getInstance()
                val mod = py.getModule("android_runner")
                mod.callAttr(
                    "run_analysis",
                    outDir,
                    startDate,
                    endDate,
                    startHour,
                    endHour,
                    nsUrl,
                    apiToken,
                    excludeTt
                ).toString()
            } catch (e: Exception) {
                JSONObject().apply {
                    put("ok", false)
                    put("log", e.stackTraceToString())
                    put("advice", "Hiba miatt nem készült elemzés.")
                    put("main_png", "")
                    put("iob_png", "")
                }.toString()
            }

            runOnUiThread {
                if (isFinishing || isDestroyed) return@runOnUiThread
                progressBar.visibility = View.GONE
                btnRun.isEnabled = true

                val obj = JSONObject(resultJson)
                val ok = obj.optBoolean("ok", false)
                val logText = obj.optString("log", "")
                val adviceText = obj.optString("advice", "")
                mainPngPath = obj.optString("main_png", "")
                iobPngPath = obj.optString("iob_png", "")

                tvLog.text = if (logText.isNotEmpty()) logText else "(nincs konzol kimenet)"
                tvAdvice.text = if (adviceText.isNotEmpty()) adviceText else "(nincs elemzés)"
                tvStatus.text = when {
                    !ok -> "Hiba történt — lásd a Konzol fület."
                    mainPngPath.isEmpty() -> "Lefutott, de nincs elegendő adat (lásd Elemzés/Konzol)."
                    else -> "Kész: $startDate – $endDate ($startHour:00–$endHour:00)"
                }
                btnShare.isEnabled = mainPngPath.isNotEmpty() || iobPngPath.isNotEmpty()
                renderActiveTab()
            }
        }
    }

    private fun renderActiveTab() {
        when (activeTabId) {
            R.id.btnTabMain -> showPng(mainPngPath)
            R.id.btnTabIob -> showPng(iobPngPath)
            R.id.btnTabAdvice -> {
                webView.visibility = View.GONE
                scrollLog.visibility = View.GONE
                scrollAdvice.visibility = View.VISIBLE
            }
            R.id.btnTabLog -> {
                webView.visibility = View.GONE
                scrollAdvice.visibility = View.GONE
                scrollLog.visibility = View.VISIBLE
            }
        }
    }

    private fun showPng(path: String) {
        scrollAdvice.visibility = View.GONE
        scrollLog.visibility = View.GONE
        webView.visibility = View.VISIBLE
        if (path.isEmpty() || !File(path).exists()) {
            webView.loadData(
                "<html><body style='font-family:sans-serif;padding:24px;color:#555;'>Nincs megjeleníthető ábra.</body></html>",
                "text/html",
                "utf-8"
            )
            return
        }
        val file = File(path)
        val html = """
            <html>
              <body style="margin:0;padding:0;background:#ffffff;">
                <img src="file://${file.absolutePath}?t=${System.currentTimeMillis()}"
                     style="width:100%;height:auto;display:block;" />
              </body>
            </html>
        """.trimIndent()
        webView.loadDataWithBaseURL("file://${file.parent}/", html, "text/html", "utf-8", null)
    }

    private fun shareCurrentPng() {
        val path = if (activeTabId == R.id.btnTabIob && iobPngPath.isNotEmpty()) iobPngPath else mainPngPath
        val file = File(path)
        if (path.isEmpty() || !file.exists()) return
        val uri = FileProvider.getUriForFile(this, "${packageName}.fileprovider", file)
        val intent = Intent(Intent.ACTION_SEND).apply {
            type = "image/png"
            putExtra(Intent.EXTRA_STREAM, uri)
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }
        startActivity(Intent.createChooser(intent, "Grafikon megosztása"))
    }

    override fun onDestroy() {
        super.onDestroy()
        executor.shutdownNow()
    }
}
